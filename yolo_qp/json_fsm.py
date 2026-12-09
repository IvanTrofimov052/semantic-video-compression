#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Constrained decoding: LLM может выдать только валидный JSON заданной
формы. Ядро -- символьный FSM с шагами трёх типов:

  ("lit", text)   литерал: только эти символы по порядку
  ("str", "")     произвольный текст до закрывающей кавычки
                  (кавычки и "\\" внутри запрещены)
  ("enum", (метки,))  ровно одна метка из списка (альтернация)
  ("arr", (id,))  массив 0..max_obj реальных id (запятые обязательны)
                  -- тип для пофрейменной разметки

Готовые FSM:

  BatchFsm  -- {"important_by_frame":{"<кадры батча>":[id,...],...}},
               ключи = номера кадров батча, значения = реальные id
  SceneFsm  -- {"summary":"<текст>","scene_type":"<метка из списка>"}

На каждом шаге генерации разрешённые токены -> аддитивная маска
логитов (запрещённые = -1e9) через logits_processors mlx_lm.

Зачем не xgrammar: тянет torch (~сотни MB), который не влезает в
диск; этот движок -- без зависимостей и знает конкретику батча.
"""
from collections import defaultdict

import mlx.core as mx
import numpy as np

# фазы внутри шага
LIT, DONE, COMMA, STR, EXPECT = 0, 1, 2, 3, 4

# ------------------------------------------------------------- токены ----

_DEC_CACHE = {}     # id(tokenizer) -> [строка по токену]
_IDX1_CACHE = {}    # id(tokenizer) -> {первый_символ: [(второй, id)]}
_DIGIT_CACHE = {}   # id(tokenizer) -> [ids, начинающиеся с цифры]
_CLOSE_CACHE = {}   # id(tokenizer) -> [ids, начинающиеся с "]"


def _hf(tokenizer):
    """Сырой HF-токенизатор из-под обёртки mlx_lm (у неё нет len())."""
    return getattr(tokenizer, "_tokenizer", tokenizer)


def _byte_rev():
    """Обратная таблица GPT-2 bytes_to_unicode (llama-токенизаторы
    используют её): символ кусочка -> байт."""
    bs = (list(range(33, 127)) + list(range(161, 173))
          + list(range(174, 256)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _decode_map(tokenizer):
    """id -> декодированная строка (кэш на процесс). Быстрый путь через
    convert_ids_to_tokens + байтовую таблицу, с проверкой по decode();
    при расхождении -- медленный честный путь."""
    key = id(tokenizer)
    if key in _DEC_CACHE:
        return _DEC_CACHE[key]
    hf = _hf(tokenizer)
    n = len(hf)
    try:
        rev = _byte_rev()
        pieces = hf.convert_ids_to_tokens(list(range(n)))
        dec = []
        for p in pieces:
            if p is None:
                dec.append("")
                continue
            try:
                bs = bytes(rev[ch] for ch in p)
                dec.append(bs.decode("utf-8", errors="replace"))
            except KeyError:
                dec.append(p)      # спецтокены и пр. -- как есть
        import random
        sample = random.Random(0).sample(range(n), 50)
        ok = all(dec[i] == hf.decode([i]) for i in sample
                 if hf.decode([i]) != "")
        if not ok:
            raise RuntimeError("byte-путь разошёлся с decode()")
    except Exception:
        dec = [hf.decode([i]) for i in range(n)]
    _DEC_CACHE[key] = dec
    return dec


def _indexes(dec):
    idx1 = defaultdict(list)
    digits, closes = [], []
    for i, s in enumerate(dec):
        if not s:
            continue
        c1 = s[0]
        if c1 in "0123456789":
            digits.append(i)
        elif c1 == "]":
            closes.append(i)
        idx1[c1].append((s[1] if len(s) > 1 else None, i))
    return dict(idx1), digits, closes


# ------------------------------------------------------------ ядро FSM ---

class FsmCore:
    """Обобщённый символьный FSM + маски логитов + процессор mlx_lm.

    Состояние -- (si, фаза, счётчик, смещение):
      литерал:  (si, LIT, off, 0)
      массив:   (si, DONE, k, 0) -- k id готовы; ']' или (k<max) ','
                (si, COMMA, k, 0) / (si, 10+j, k, off) -- внутри id #j
      строка:   (si, STR, 0, 0)   -- любой текст до '"'
      enum:     (si, EXPECT, 0, 0) -- ожидание первой буквы метки
                (si, 10+j, 0, off) -- внутри метки #j
    """

    def __init__(self, steps, tokenizer, max_obj=0):
        self.steps = steps
        self.max_obj = max_obj
        self.dec = _decode_map(tokenizer)
        k = id(tokenizer)
        if k not in _IDX1_CACHE:
            i1, dg, cl = _indexes(self.dec)
            _IDX1_CACHE[k] = i1
            _DIGIT_CACHE[k] = dg
            _CLOSE_CACHE[k] = cl
        self.idx1 = _IDX1_CACHE[k]
        self.digit_ids = _DIGIT_CACHE[k]
        self.close_ids = _CLOSE_CACHE[k]
        eos = getattr(tokenizer, "eos_token_ids", None)
        if not eos:
            e = getattr(tokenizer, "eos_token_id", None)
            eos = {e} if e is not None else set()
        self.eos_ids = set(eos)
        self.n = len(self.dec)
        self._mask_cache = {}

    # ---- вход в шаг ----
    def _enter(self, si):
        if si >= len(self.steps):
            return (si, LIT, 0, 0)          # финал
        kind = self.steps[si][0]
        if kind == "arr":
            return (si, DONE, 0, 0)
        if kind == "str":
            return (si, STR, 0, 0)
        if kind == "enum":
            return (si, EXPECT, 0, 0)
        return (si, LIT, 0, 0)

    # ---- символьное движение ----
    def _advance(self, state, ch):
        si, phase, c, d = state
        if si >= len(self.steps):
            return None                      # финал: символов больше нет
        kind, payload = self.steps[si]

        if kind == "lit":
            if phase != LIT or c >= len(payload) or ch != payload[c]:
                return None
            c += 1
            if c == len(payload):
                return self._enter(si + 1)
            return (si, LIT, c, 0)

        if kind == "str":
            if phase != STR:
                return None
            if ch == '"':
                return self._enter(si + 1)
            if ch == "\\":
                return None                  # escape-последовательности
            return (si, STR, 0, 0)

        if kind == "enum":
            cands = payload
            if phase == EXPECT:              # первый символ метки
                for j, cand in enumerate(cands):
                    if cand and ch == cand[0]:
                        if len(cand) == 1:
                            return self._enter(si + 1)
                        return (si, 10 + j, 0, 1)
                return None
            if phase >= 10:                  # внутри метки #j
                j = phase - 10
                cand = cands[j]
                if d < len(cand) and ch == cand[d]:
                    if d + 1 < len(cand):
                        return (si, phase, 0, d + 1)
                    return self._enter(si + 1)
                return None
            return None

        # массив
        cands = payload
        if phase == DONE:
            if ch == "]":
                return self._enter(si + 1)
            if 0 < c < self.max_obj and ch == ",":
                return (si, COMMA, c, 0)
            if c == 0:                       # пустой массив: первый id
                for j, cand in enumerate(cands):
                    if cand and ch == cand[0]:
                        if len(cand) == 1:
                            return (si, DONE, 1, 0)
                        return (si, 10 + j, 1, 1)
            return None                      # id без запятой -- невалиден
        if phase == COMMA:                   # после запятой -- только id
            for j, cand in enumerate(cands):
                if cand and ch == cand[0]:
                    if len(cand) == 1:
                        return (si, DONE, c + 1, 0)
                    return (si, 10 + j, c + 1, 1)
            return None
        if phase >= 10:                      # внутри id #j
            j = phase - 10
            cand = cands[j]
            if d < len(cand) and ch == cand[d]:
                if d + 1 < len(cand):
                    return (si, phase, c, d + 1)
                return (si, DONE, c, 0)      # id завершён
            return None
        return None

    def _walk(self, state, s):
        for ch in s:
            if state is None:
                return None
            state = self._advance(state, ch)
        return state

    def final(self, state):
        return state is not None and state[0] >= len(self.steps)

    # ---- разрешённые токены в состоянии ----
    def allowed(self, state):
        if self.final(state):
            return list(self.eos_ids)
        si, phase, c, d = state
        kind, payload = self.steps[si]
        if kind == "lit":
            rem = payload[c:]
            res = []
            for c2, i in self.idx1.get(rem[0], ()):
                s = self.dec[i]
                if s and rem.startswith(s):
                    res.append(i)
            return res
        if kind == "str":
            # любой токен, проходящий по FSM из строки (без незакрытых
            # кавычек); один раз сканируем весь словарь -- это ~секунда,
            # кэшируется маской состояния
            res = []
            st = (si, STR, 0, 0)
            for i, s in enumerate(self.dec):
                if s and self._walk(st, s) is not None:
                    res.append(i)
            return res
        if kind == "enum":
            cands = payload
            if phase == EXPECT:
                firsts = {cand[0] for cand in cands if cand}
                res = []
                for ch in firsts:
                    for c2, i in self.idx1.get(ch, ()):
                        s = self.dec[i]
                        if s and self._walk(state, s) is not None:
                            res.append(i)
                return res
            cand = cands[phase - 10]
            res = []
            for c2, i in self.idx1.get(cand[d], ()):
                s = self.dec[i]
                if s and self._walk(state, s) is not None:
                    res.append(i)
            return res
        # массив: цифры/запятые, в DONE дополнительно "]"
        cand_ids = self.digit_ids
        if phase == DONE:
            cand_ids = self.digit_ids + self.close_ids
        res = []
        for i in cand_ids:
            s = self.dec[i]
            if s and self._walk(state, s) is not None:
                res.append(i)
        return res

    def mask_vec(self, state):
        m = self._mask_cache.get(state)
        if m is None:
            allowed = set(self.allowed(state))
            buf = bytearray(self.n)
            for i in allowed:
                buf[i] = 1
            m = mx.array(
                np.frombuffer(bytes(buf), dtype=np.uint8).astype(np.float32))
            m = mx.where(m == 0, mx.array(-1e9, dtype=m.dtype),
                         mx.array(0.0, dtype=m.dtype))
            self._mask_cache[state] = m
        return m

    # ---- процессор для mlx_lm ----
    def make_processor(self):
        """Callable[[tokens, logits], logits] для stream_generate.

        mlx_lm подаёт НЕ «промпт+ответ», а хвост промпта + токены
        ответа, поэтому кормим по проходимости: токен, не проходящий
        по FSM от текущего состояния, -- хвост промпта, пропускаем."""
        st = {"state": self._enter(0), "fed": 0, "dead": False}

        def proc(tokens, logits):
            ids = tokens.tolist()
            while st["fed"] < len(ids):
                tid = ids[st["fed"]]
                st["fed"] += 1
                if self.final(st["state"]):
                    if tid not in self.eos_ids:
                        st["dead"] = True
                else:
                    s = self.dec[tid] if tid < self.n else ""
                    ns = self._walk(st["state"], s) if s else None
                    if ns is not None:
                        st["state"] = ns
            state = (len(self.steps), LIT, 0, 0) if st["dead"] \
                else st["state"]
            return logits + self.mask_vec(state)

        return proc


# ------------------------------------------------------- готовые FSM ----

class BatchFsm(FsmCore):
    """Пофрейменная разметка: {"important_by_frame":{"<кадры
    батча>":[id,...],...}}. Ключи и значения -- только реальные."""

    def __init__(self, batch, tokenizer, id_sets, max_obj=3):
        batch = [str(f) for f in batch]
        steps = [("lit", '{"important_by_frame":{')]
        for i, f in enumerate(batch):
            steps.append(("lit", f'"{f}":['))
            cands = tuple(str(x) for x in id_sets.get(int(f), []))
            steps.append(("arr", cands))
            steps.append(("lit", "}" if i == len(batch) - 1 else ","))
        steps.append(("lit", "}"))
        super().__init__(steps, tokenizer, max_obj=max_obj)


class SceneFsm(FsmCore):
    """Сцена: {"summary":"<любой текст>","scene_type":"<любая метка>"}
    -- обе строки свободные, LLM сама придумывает метку; FSM
    гарантирует только валидность JSON."""

    def __init__(self, tokenizer):
        steps = [("lit", '{"summary":"'),
                 ("str", ""),
                 # запятая сразу: закрывающую кавычку summary излучил
                 # str-шаг; лишняя кавычка здесь ломала JSON ("..."",")
                 ("lit", ',"scene_type":"'),
                 ("str", ""),
                 # только скобка: закрывающую кавычку scene_type излучил
                 # str-шаг (в enum-версии кавычка была нужна -- там её
                 # давал литерал)
                 ("lit", '}')]
        super().__init__(steps, tokenizer, max_obj=0)
