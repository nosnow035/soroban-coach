"""Check the かけ算 / わり算 plans of the 四則演算 version, without the camera.

  uv run tools/check_plans.py

1. the examples: かけ算 by 両落とし (the method used, 2026-11-24) as the soroban schools' pages show them
   (よみかきそろばんくらぶ 12×34, まなぶてらす 782×58, たかなし珠算教室 245×789, 100日後にそろばん完全マスター
   36×51): the order of the 九九 and where the first answer goes; then the examples of 文部科学省
   「参考資料２ 珠算編」 (わり算 pp. 53-65, and the 片落とし of かけ算 pp. 35-43, kept as config Mulmethod =
   kataotoshi) on a 7-column abacus: which column each step changes, in which order, the board after it.
2. all problems: every かけ算 / わり算 of the sizes that fit on 7 columns (larger sizes: 20000 random
   ones) is planned and played through: each step changes the board the right way, the last board is
   the answer, and the bead moves of every step can be listed.  Also counted: the わり算 that need
   商の修正 (the problems avoid them), and the plans in which a board comes again (the coach must not take
   such a board for a step done - see the coach's tick).
3. the problem maker: the problems for several seeds are sound.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from soroban import coach_plan as P  # noqa: E402

N = 7
fails = []


def check(ok, what):
    print(('ok    ' if ok else 'FAIL  ') + what)
    if not ok:
        fails.append(what)


def cols_changed(a, b, n=N):
    da, db = P.digits_of(a, n), P.digits_of(b, n)
    return [c for c in range(n) if da[c] != db[c]]


def show(p, n=N):
    """The steps as (kind, column, digit, board) after the ご破算 and the first number."""
    out = []
    for s in P.plan(p, n)[2:]:
        out.append((s['kind'], s['col'], s['digit'], s['target']))
    return out


# ---- 1. the examples --------------------------------------------------------------------------------
print('== 1a. かけ算 by 両落とし (7 columns; column 0 = leftmost, 6 = rightmost)')


def kuku_order(p):
    """The 九九 of the plan in order, e.g. ['1×3', '1×4', '2×3', '2×4'] (one entry per 九九)."""
    out = []
    for s in P.plan(p, N)[1:]:
        k = s['title'].split('＝')[0]
        if not out or out[-1] != k or s['col'] <= prev_col:
            out.append(k)
        prev_col = s['col']
    return out


A, B = 'kakerareru', 'kakeru'                         # the two orders (coach_plan MUL_ORDER_NAME)
for a, b, mo, order, first_col, src in (
        (27, 82, B, ['2×8', '7×8', '2×2', '7×2'], 4, 'B, the order used (the user: 2×8 then 7×8)'),
        (36, 24, B, ['3×2', '6×2', '3×4', '6×4'], 4, 'B, coeteco: 3×2→6×2→3×4→6×4'),
        (27, 82, A, ['2×8', '2×2', '7×8', '7×2'], 4, 'A'),
        (12, 34, A, ['1×3', '1×4', '2×3', '2×4'], 4, 'A, よみかきそろばんくらぶ: 1×3→1×4→2×3→2×4'),
        (782, 58, A, ['7×5', '7×8', '8×5', '8×8', '2×5', '2×8'], 5, 'A, まなぶてらす: 7×5→7×8→8×5→8×8→2×5→2×8, 5桁目から'),
        (245, 789, A, ['2×7', '2×8', '2×9', '4×7', '4×8', '4×9', '5×7', '5×8', '5×9'], 6, 'A, たかなし珠算教室: 2×7, 2×8, 2×9, 4×7 ...'),
        (36, 51, A, ['3×5', '3×1', '6×5', '6×1'], 4, 'A, 100日後にそろばん完全マスター: 4桁目から')):
    p = {'a': a, 'b': b, 'op': 'mul', 'ans': a * b, 'order': mo}
    st = P.plan(p, N)
    got = kuku_order(p)
    t1 = st[1]['col'] if int(st[1]['title'].split('＝')[1][:2]) >= 10 else st[1]['col'] - 1   # the 1st 九九's tens
    check(got == order and st[-1]['target'] == a * b and st[0]['kind'] == 'clear' and
          all(s['kind'] == 'add' for s in st[1:]),
          '%d × %d = %d: 九九 %s (%s)' % (a, b, a * b, '→'.join(got), src))
    check(N - t1 == first_col,
          '%d × %d: the first 九九 answer starts in the %d column from the right' % (a, b, first_col))
    if (a, b) == (36, 51):
        six = [s for s in st if s['title'].startswith('6×5')][0]
        check(N - six['col'] == 3, '36 × 51: 6×5 starts in the 3rd column (1 + 2)')
for s in P.plan({'a': 27, 'b': 82, 'op': 'mul', 'ans': 2214}, N)[1:]:
    print('      ', s['title'])

print('== 1b. 文部科学省「参考資料２ 珠算編」: わり算, and 片落とし (7 columns)')
# 34×2: 34 at columns 3-4; 4 off, 8 two columns right of it; 3 off, 6 two columns right of it
ex = [
    ({'a': 34, 'b': 2, 'op': 'mul', 'method': 'kataotoshi', 'ans': 68}, 3400,
     [('sub', 4, 4, 3000), ('add', 6, 8, 3008), ('sub', 3, 3, 8), ('add', 5, 6, 68)]),
    # 16×4: 6 off, 24 just right of it; 1 off, 4 two columns right of it
    ({'a': 16, 'b': 4, 'op': 'mul', 'method': 'kataotoshi', 'ans': 64}, 1600,
     [('sub', 4, 6, 1000), ('add', 5, 2, 1020), ('add', 6, 4, 1024), ('sub', 3, 1, 24), ('add', 5, 4, 64)]),
    # 3×46: 3 off, 12 just right of it, 18 one column further right
    ({'a': 3, 'b': 46, 'op': 'mul', 'method': 'kataotoshi', 'ans': 138}, 3000,
     [('sub', 3, 3, 0), ('add', 4, 1, 100), ('add', 5, 2, 120), ('add', 5, 1, 130), ('add', 6, 8, 138)]),
    # 68÷2: 3 two columns left of 6, take 6; 4 two columns left of 8, take 8 -> 34 at columns 3-4
    ({'a': 68, 'b': 2, 'op': 'div', 'ans': 34, 'rem': 0}, 68,
     [('add', 3, 3, 3068), ('sub', 5, 6, 3008), ('add', 4, 4, 3408), ('sub', 6, 8, 3400)]),
    # 52÷4: 1 two left of 5, take 4; 12 is left: 3 just left of it, take 12
    ({'a': 52, 'b': 4, 'op': 'div', 'ans': 13, 'rem': 0}, 52,
     [('add', 3, 1, 1052), ('sub', 5, 4, 1012), ('add', 4, 3, 1312), ('sub', 5, 1, 1302), ('sub', 6, 2, 1300)]),
    # 736÷4: 1 two left of 7, take 4; 33: 8 just left, take 32; 16: 4 just left, take 16 -> 184
    ({'a': 736, 'b': 4, 'op': 'div', 'ans': 184, 'rem': 0}, 736,
     [('add', 2, 1, 10736), ('sub', 4, 4, 10336), ('add', 3, 8, 18336), ('sub', 4, 3, 18036),
      ('sub', 5, 2, 18016), ('add', 4, 4, 18416), ('sub', 5, 1, 18406), ('sub', 6, 6, 18400)]),
    # 72÷24: 7÷2 -> 3 two left of 7, take 6 (3×2), then 12 (3×4) one column lower
    ({'a': 72, 'b': 24, 'op': 'div', 'ans': 3, 'rem': 0}, 72,
     [('add', 3, 3, 3072), ('sub', 5, 6, 3012), ('sub', 5, 1, 3002), ('sub', 6, 2, 3000)]),
    # 120÷30: 12÷3 -> 4 just left of 12, take 12 (4×3), nothing for 4×0
    ({'a': 120, 'b': 30, 'op': 'div', 'ans': 4, 'rem': 0}, 120,
     [('add', 3, 4, 4120), ('sub', 4, 1, 4020), ('sub', 5, 2, 4000)]),
    # 695÷3 = 231 あまり 2 (textbook 4.1 3.(4))
    ({'a': 695, 'b': 3, 'op': 'div', 'ans': 231, 'rem': 2}, 695,
     [('add', 2, 2, 20695), ('sub', 4, 6, 20095), ('add', 3, 3, 23095), ('sub', 5, 9, 23005),
      ('add', 4, 1, 23105), ('sub', 6, 3, 23102)]),
]
for p, set_board, want in ex:
    st = P.plan(p, N)
    got = show(p)
    name = '%d %s %d' % (p['a'], P.OP_SIGN[p['op']], p['b'])
    check(st[1]['target'] == set_board, '%s: the first number is put as %07d' % (name, st[1]['target']))
    check(got == want, '%s: steps %s' % (name, ' '.join('%s@%d:%d' % (k, c, d) for k, c, d, _ in got)))
    check(st[-1]['target'] == P.answer_board(p, N), '%s: the board ends as %07d (answer %s)' % (
        name, st[-1]['target'], P.answer_text(p)))
for s in P.plan({'a': 736, 'b': 4, 'op': 'div', 'ans': 184, 'rem': 0}, N)[2:]:
    print('      ', s['title'])
for s in P.plan({'a': 72, 'b': 24, 'op': 'div', 'ans': 3, 'rem': 0}, N)[2:]:
    print('      ', s['title'])
check(P.needs_correction({'a': 81, 'b': 27, 'op': 'div', 'ans': 3, 'rem': 0}),
      '81 ÷ 27 (8÷2 -> 4 is too big) needs 商の修正 (textbook 4.2 2.(3))')
check(not P.needs_correction({'a': 72, 'b': 24, 'op': 'div', 'ans': 3, 'rem': 0}), '72 ÷ 24 does not')

# ---- 2. every problem that fits ---------------------------------------------------------------------
print('== 2. every problem of these sizes on %d columns' % N)


def play(p, n=N):
    """'' when every step changes the board and its bead moves can be listed."""
    st = P.plan(p, n)
    prev = None
    for s in st:
        if prev is not None and s['target'] == prev:
            return 'a step that changes nothing'
        if s['kind'] in ('add', 'sub') and prev is not None:
            if not P.groups(prev, s, n):
                return 'no bead moves'
            if s['kind'] == 'add' and s['target'] <= prev or s['kind'] == 'sub' and s['target'] >= prev:
                return 'a step goes the wrong way'
        prev = s['target']
    return P.check_plan(p, n)


def repeats(p, n=N):
    ts = [s['target'] for s in P.plan(p, n)]
    return len(set(ts)) != len(ts)


def numbers(d):
    return range(2, 10) if d == 1 else range(10 ** (d - 1), 10 ** d)


import random  # noqa: E402

SAMPLE = 20000                                           # larger sizes: this many random problems
rng = random.Random(1)
t0 = time.time()
for method, mo, sizes in (('ryoootoshi', 'kakeru', ((1, 1), (2, 1), (3, 1), (1, 2), (2, 2), (4, 1), (3, 2), (5, 1),
                                                   (4, 2), (3, 3), (6, 1), (5, 2), (4, 3))),
                          ('ryoootoshi', 'kakerareru', ((2, 2), (3, 2), (4, 3))),
                          ('kataotoshi', None, ((1, 1), (2, 1), (2, 2), (3, 2), (5, 1), (3, 3)))):
  for da, db in sizes:
    pairs = [(a, b) for a in numbers(da) for b in numbers(db)] if len(numbers(da)) * len(numbers(db)) <= 10000 \
        else [(rng.choice(numbers(da)), rng.choice(numbers(db))) for _ in range(SAMPLE)]
    bad, rep = [], 0
    for a, b in pairs:
        p = {'a': a, 'b': b, 'op': 'mul', 'ans': a * b, 'method': method, 'order': mo}
        why = play(p)
        rep += repeats(p)
        if why:
            bad.append((a, b, why))
    check(not bad, 'かけ算 (%s%s) %d けた × %d けた: %d problems%s, %d bad %s; a board comes again in %d' % (
        P.MUL_METHOD_NAME[method], ', ' + P.MUL_ORDER_NAME[mo] if mo else '', da, db, len(pairs), '' if len(pairs) < SAMPLE else ' (random)', len(bad),
        bad[:3], rep))
for da, db in ((1, 1), (2, 1), (3, 1), (2, 2), (4, 1), (5, 1), (3, 2), (4, 2), (5, 2), (5, 3)):
    every = [(a, b) for b in numbers(db) for a in range(max(b, 10 ** (da - 1)), 10 ** da)] \
        if len(numbers(db)) * 10 ** da <= 100000 else None
    pairs = every
    if pairs is None:
        pairs = []
        while len(pairs) < SAMPLE:
            b = rng.choice(numbers(db))
            a = rng.randint(10 ** (da - 1), 10 ** da - 1)
            if a >= b:
                pairs.append((a, b))
    bad, corr, rep = [], 0, 0
    for a, b in pairs:
        q, r = divmod(a, b)
        p = {'a': a, 'b': b, 'op': 'div', 'ans': q, 'rem': r}
        corr += P.needs_correction(p)
        rep += repeats(p)
        why = play(p)
        if why:
            bad.append((a, b, why))
    check(not bad, 'わり算 %d けた ÷ %d けた: %d problems%s (with remainders), %d bad %s; %d need 商の修正; a board comes again in %d' % (
        da, db, len(pairs), '' if every else ' (random)', len(bad), bad[:3], corr, rep))
print('      (%.1f s)' % (time.time() - t0))

# ---- 3. the problem maker ---------------------------------------------------------------------------
print('== 3. problems made')
for mode, mul, div, rem in (('mul', (2, 1), (2, 1), False), ('mul', (2, 2), (2, 1), False), ('mul', (4, 3), (2, 1), False),
                            ('div', (2, 1), (2, 1), False), ('div', (3, 1), (3, 1), False),
                            ('div', (3, 2), (3, 2), False), ('div', (3, 1), (3, 1), True),
                            ('all', (2, 1), (3, 1), False)):
    probs = [q for seed in range(200) for q in P.problems(5, seed, mode, 3, mul, div, rem)]
    bad = [q for q in probs if P.check_plan(q, N) or P.needs_correction(q)]
    sizes = {(len(str(q['a'])), len(str(q['b']))) for q in probs if q['op'] in ('mul', 'div')}
    exact = sum(1 for q in probs if q['op'] == 'div' and not q.get('rem'))
    ndiv = sum(1 for q in probs if q['op'] == 'div')
    check(not bad, '%s %s: %d problems, %d bad, sizes %s, わり算 without remainder %d / %d' % (
        mode, mul if mode == 'mul' else div if mode == 'div' else (mul, div), len(probs), len(bad),
        sorted(sizes), exact, ndiv))

# ---- 3b. 毎回ちがう問題 (Randomproblems, 2026-11-25) -----------------------------------------------------
print('== 3b. random problems (a new seed at each start)')
from collections import Counter  # noqa: E402
t0 = time.time()
for mode, d, mul, div, rem in (('add', 1, (2, 1), (2, 1), False), ('add', 3, (2, 1), (2, 1), False),
                               ('add', 6, (2, 1), (2, 1), False), ('sub', 1, (2, 1), (2, 1), False),
                               ('sub', 3, (2, 1), (2, 1), False), ('mix', 2, (2, 1), (2, 1), False),
                               ('mul', 3, (1, 1), (2, 1), False), ('mul', 3, (2, 2), (2, 1), False),
                               ('mul', 3, (4, 3), (2, 1), False), ('div', 3, (2, 1), (2, 1), False),
                               ('div', 3, (2, 1), (3, 2), False), ('div', 3, (2, 1), (5, 3), True),
                               ('all', 3, (2, 1), (3, 1), False)):
    sets = [P.random_problems(5, seed, mode, N, d, mul, div, rem) for seed in range(1, 301)]
    probs = [q for s in sets for q in s]
    bad = [q for q in probs if not P.sound_problem(q, N)]
    twice = sum(1 for s in sets if len({(q['op'], q['a'], q['b']) for q in s}) < len(s))
    want = {'mix': ['add', 'sub'], 'all': ['add', 'sub', 'mul', 'div']}.get(mode, [mode])
    ops = [Counter(q['op'] for q in s) for s in sets]
    uneven = sum(1 for c in ops if max(c[k] for k in want) - min(c[k] for k in want) > 1 or set(c) - set(want))
    techs = Counter(k for q in probs for k in P.tech_kinds(q, N))
    no_mix = sum(1 for s in sets if len({k for q in s for k in P.tech_kinds(q, N)}) < 2)
    distinct = len({tuple((q['op'], q['a'], q['b']) for q in s) for s in sets})
    check(not bad and not twice and not uneven, '%s %s: %d sets, %d different; %d bad, %d with a problem twice, '
          '%d with the operations uneven; steps 直接 %d / 5の補数 %d / 10の補数 %d; sets with one technique only %d' % (
              mode, d if mode in ('add', 'sub', 'mix') else mul if mode == 'mul' else div if mode == 'div' else (d, mul, div),
              len(sets), distinct, len(bad), twice, uneven, techs['d'], techs['5'], techs['10'], no_mix))
check(P.random_problems(5, 123456, 'all', N, 3, (2, 1), (3, 1)) == P.random_problems(5, 123456, 'all', N, 3, (2, 1), (3, 1)),
      'the same seed makes the same set again')
small = P.random_problems(99, 7, 'mul', N, 3, (1, 1))
check(all(P.sound_problem(q, N) for q in small) and len({(q['a'], q['b']) for q in small}) == 64,
      'かけ算 1 桁 × 1 桁, 99 problems: all sound, all %d different ones used before any comes again' % 64)
seeds = {P.new_seed() for _ in range(1000)}
check(len(seeds) > 990 and min(seeds) >= 1 and max(seeds) < 1000000, 'new seeds: %d different of 1000' % len(seeds))
print('      (%.1f s)' % (time.time() - t0))

same = P.problems(5, 42, 'add', 3) == P.problems(5, 42, 'add', 3) and \
    [(q['a'], q['b']) for q in P.problems(5, 42, 'add', 3)] == [(754, 214), (125, 859), (381, 350), (328, 242), (854, 204)]
check(same, '足し算 Seed 42 still gives (754,214) (125,859) (381,350) (328,242) (854,204)')
print('ALL OK' if not fails else '%d FAILED' % len(fails))
sys.exit(1 if fails else 0)
