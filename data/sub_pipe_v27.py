#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Whisper 四版合并字幕流水线(确定性部分脚本化,模型只做判断和翻译)。

目录 <dir> 里放 4 个 Whisper JSON,文件名需含 turbo / q8(或 large、v3),无VAD 版含 novad。

  第1步  python sub_pipe_v27.py prep  <dir>
         → <dir>/work/decisions.json(平票与存疑块,待模型判断)、report_part1.md
  模型:  编辑 decisions.json
         ties[*].choice 填 "A"(底稿写法) / "B"(另一方写法) / "?"(无法区分),reason 写依据
         uncertain[*].infer 可选:各版都不通时填推断写法(用词须来自某一版),reason 写依据
  第2步  python sub_pipe_v27.py lines <dir>
         → <dir>/work/lines.json(英文已断句、已计时、已补漏,zh 留空)
  模型:  给 lines.json 每条填 zh(≤24字,忠实英文原意)。不要改 en/flag/note,除非确有听写依据。
  第3步  python sub_pipe_v27.py build <dir>
         → <dir>/中英双语.ass 和 <dir>/报告.md(全部自检为代码实测值)
  省token新增(不改任何规则和输出):
    prep  同时写 work/ties_todo.tsv(只含 choice 为空的平票块,一行一块)
    ties  <dir>  读 work/ties_fill.tsv(id<TAB>A|B|?<TAB>reason)回填 decisions.json,自动块不覆盖
    infer <dir>  读 work/infer_fill.tsv(id<TAB>infer<TAB>reason)回填存疑块
    lines 同时写 work/lines_todo.tsv(id<TAB>en)
    zh    <dir>  读 work/zh.tsv(id<TAB>zh)回填 lines.json
    build 结束只打印 未达标项 + 第8节自检 + 需核对的时间条(报告.md 仍完整)

只用 Python 标准库。规则对应提示词的 0~8 步;参数集中在 P 里。
"""
import sys, os, json, re, glob, difflib, random

VERSION = 'v27-20261125-省token(待办TSV+回填命令+摘要输出)-灰区0.30-0.55-交叉核对首末词-Podlodka第五票+存疑时间PD参照+句尾回推采用+匹配同分选紧凑+补漏并入+长VAD句估算条定位+长间隙拆分'  # 文件名后缀 v27 与此一致   # 每次改脚本时更新;prep/lines/build 开头都会打印
from collections import Counter

P = dict(lowconf=0.70, mishear=0.60, hall_dur=20.0, win=1.5, match=0.6, maxdur=8.0,
         zh_max=24, zh_hard=28, zh_ratio=0.05, en_max=85, long_seg=12.0, gap=8.0, near=3.0, seed=20261124,
         dedup_t=12.0, dup_win=60.0, auto_p=0.55, auto_lo=0.30, vw_slack=3.0)
RESP = {'yeah', 'yes', 'no', 'okay', 'ok', 'cool', 'alright', 'nah', 'yep', 'yup', 'right',
        'sure', 'oh', 'ah', 'huh', 'thanks', 'all right', 'oh okay', 'yeah yeah', 'no no',
        "that's cool", 'oh ok', 'ah okay', 'probably not', 'top drawer', 'thank you'}
FILL = {'um', 'uh', 'erm', 'er', 'hmm', 'mm', 'umm'}
HALL_RE = re.compile(
    r"^(thank you( very much| for watching| so much)?|thanks for watching|i'?m sorry|music|um+|you|"
    r"i'?m going to (do it again|go to the next one|go ahead and take a few more minutes to read some of the comments|"
    r"take a few minutes to read this))[.!?]*$", re.I)
EQUIV = [(r"\bgonna\b", "going to"), (r"\bwanna\b", "want to"), (r"\bok\b", "okay"), (r"\bah\b", "oh"),
         (r"\bit'd\b", "it would"), (r"\bshe'd\b", "she would"), (r"\bhe'd\b", "he would"),
         (r"\bvideo's\b", "video is")]
NAME = {'TV': 'turbo+VAD', 'TN': 'turbo无VAD', 'QV': 'q8+VAD', 'QN': 'q8无VAD'}
FAM = {'TV': 'turbo', 'TN': 'turbo', 'QV': 'q8', 'QN': 'q8'}
AMBER, RED, GRAY = r'\c&H00BFFF&', r'\c&H0045FF&', r'\c&HB0B0B0&'


# ---------------------------------------------------------------- 基础
def key(w):
    return re.sub(r"[^a-z0-9']", '', w.lower().replace('\u2019', "'"))


def nz(keys):
    s = ' '.join(k for k in keys if k and k not in FILL)
    for a, b in EQUIV:
        s = re.sub(a, b, s)
    return s.replace(' ', '')


def tm(x):
    return "%02d:%05.2f" % (int(x // 60), x % 60)


def ass_t(x):
    cs = int(round(max(0, x) * 100))
    return "%d:%02d:%02d.%02d" % (cs // 360000, cs // 6000 % 60, cs // 100 % 60, cs % 100)


def wdir(d):
    p = os.path.join(d, 'work')
    os.makedirs(p, exist_ok=True)
    return p


def jdump(obj, path):
    json.dump(obj, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


def jload(path):
    return json.load(open(path, encoding='utf-8'))


def detect(d):
    m = {}
    for f in sorted(glob.glob(os.path.join(d, '*.json'))):
        n = os.path.basename(f).lower()
        if 'podlodka' in n:          # 可选第五票,另行读取
            continue
        nov = ('novad' in n) or ('no_vad' in n) or ('no-vad' in n)
        if 'turbo' in n:
            k = 'TN' if nov else 'TV'
        elif 'q8' in n or 'large' in n or 'v3' in n:
            k = 'QN' if nov else 'QV'
        else:
            continue
        if k in m:
            raise SystemExit('文件对应重复:%s 有 %s 和 %s' % (NAME[k], m[k], f))
        m[k] = f
    miss = [NAME[k] for k in ('TV', 'TN', 'QV', 'QN') if k not in m]
    if miss:
        raise SystemExit('缺少版本:' + '、'.join(miss))
    return m


def seg_words(g):
    W, cur = [], None
    for t in g.get('tokens', []):
        tx = t['text']
        if tx.startswith('[_'):
            continue
        if tx.startswith(' ') or cur is None:
            if cur:
                W.append(cur)
            cur = {'raw': tx.strip(), 's': t['offsets']['from'] / 1000, 'e': t['offsets']['to'] / 1000,
                   'p': [t.get('p', 1.0)]}
        else:
            cur['raw'] += tx
            cur['e'] = t['offsets']['to'] / 1000
            cur['p'].append(t.get('p', 1.0))
    if cur:
        W.append(cur)
    out = []
    for w in W:
        k = key(w['raw'])
        if not k:
            continue
        w['k'] = k
        w['p'] = round(sum(w['p']) / len(w['p']), 4)
        out.append(w)
    return out


def load_version(f):
    raw = open(f, 'rb').read()
    bad = []
    try:
        raw.decode('utf-8')
    except UnicodeDecodeError as e:
        bad.append(e.start)
    tr = json.loads(raw.decode('utf-8', 'replace'))['transcription']
    segs = []
    for i, g in enumerate(tr):
        toks = [t for t in g.get('tokens', []) if not t['text'].startswith('[_')]
        ap = sum(t.get('p', 1.0) for t in toks) / len(toks) if toks else 1.0
        segs.append({'i': i, 'f': g['offsets']['from'] / 1000, 't': g['offsets']['to'] / 1000,
                     'text': g['text'].strip(), 'p': round(ap, 4), 'w': seg_words(g),
                     'first_tok': (toks[0]['offsets']['from'] / 1000) if toks else None})
    return {'file': os.path.basename(f), 'bytes': len(raw), 'bad': bad, 'n_tr': len(tr), 'segs': segs}


def stats_loop(segs):
    a = b = c = 0
    for s in segs:
        if s['p'] < P['lowconf']:
            a += 1
        if s['t'] - s['f'] > 8:
            b += 1
        if s['t'] - s['f'] >= 20:
            c += 1
    return (len(segs), a, b, c)


def stats_alt(segs):
    d = [s['t'] - s['f'] for s in segs]
    return (len(segs), sum(s['p'] < P['lowconf'] for s in segs), sum(x > 8 for x in d), sum(x >= 20 for x in d))


def sim(a, b):
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def is_hall_seg(s):
    return (s['t'] - s['f']) >= P['hall_dur'] and bool(HALL_RE.match(s['text'].strip()))


# ---------------------------------------------------------------- 第1步
def prep(d):
    files = detect(d)
    V = {k: load_version(f) for k, f in files.items()}
    A = {'files': {k: V[k]['file'] for k in V}}
    chk = {}
    for k in V:
        s1, s2 = stats_loop(V[k]['segs']), stats_alt(V[k]['segs'])
        chk[k] = {'loop': s1, 'alt': s2, 'same': s1 == s2, 'len_ok': s1[0] == V[k]['n_tr'],
                  'bytes': V[k]['bytes'], 'bad': V[k]['bad'],
                  'first': V[k]['segs'][0]['f'] if V[k]['segs'] else 0,
                  'last_end': V[k]['segs'][-1]['t'] if V[k]['segs'] else 0}
    allw = {k: [w['k'] for s in V[k]['segs'] for w in s['w']] for k in V}
    ks = ['TV', 'TN', 'QV', 'QN']
    sims = {'%s~%s' % (a, b): round(sim(allw[a], allw[b]), 4) for i, a in enumerate(ks) for b in ks[i + 1:]}
    ends = [chk[k]['last_end'] for k in ks]
    end_spread = (max(ends) - min(ends)) / max(ends) if max(ends) else 0
    bad04 = [k for k in ks if not chk[k]['same'] or not chk[k]['len_ok']] + [p for p, v in sims.items() if v < 0.5]
    A.update(chk=chk, sims=sims, end_spread=round(end_spread, 4), bad04=bad04)
    if bad04:
        jdump(A, os.path.join(wdir(d), 'stop_0.4.json'))
        raise SystemExit('0.4 开工前核对未通过:%s。请检查文件是否传错。详见 work/stop_0.4.json' % bad04)

    # 0.1b VAD 词级漂移
    drift = {}
    for k in ('TV', 'QV'):
        dd = [s['f'] - s['first_tok'] for s in V[k]['segs'] if s['first_tok'] is not None]
        drift[k] = {'first': round(dd[0], 2), 'mid': round(dd[len(dd) // 2], 2), 'last': round(dd[-1], 2),
                    'gt1': sum(abs(x) > 1 for x in dd), 'n': len(dd)}
    A['drift'] = drift

    # 0.2 幻听:整句 + 句内
    hall = {'TN': [], 'QN': []}
    for k in ('TN', 'QN'):
        for s in V[k]['segs']:
            s['hall'] = is_hall_seg(s)
            if s['hall']:
                hall[k].append([round(s['f'], 2), round(s['t'], 2), s['text'][:40]])
    for k in ('TV', 'QV'):
        for s in V[k]['segs']:
            s['hall'] = False
    inword = []
    for k, o in (('TN', 'QN'), ('QN', 'TN')):
        other = [w for s in V[o]['segs'] if not s['hall'] for w in s['w']]
        oth_thank = [w['s'] for w in other if w['k'] in ('thank', 'sorry')]
        for s in V[k]['segs']:
            if s['hall']:
                continue
            ws = s['w']
            keep = [True] * len(ws)
            for i, w in enumerate(ws):
                pair = (w['k'] == 'thank' and i + 1 < len(ws) and ws[i + 1]['k'] == 'you') or \
                       (w['k'] == 'sorry' and i > 0 and ws[i - 1]['k'] in ("i'm", 'im'))
                if not pair:
                    continue
                if any(abs(t - w['s']) <= P['near'] for t in oth_thank):
                    continue
                idx = [i, i + 1] if w['k'] == 'thank' else [i - 1, i]
                for j in idx:
                    keep[j] = False
                inword.append([NAME[k], round(w['s'], 2), ' '.join(ws[j]['raw'] for j in idx)])
            s['w'] = [w for w, kp in zip(ws, keep) if kp]
            if len(s['w']) <= 1 and (s['t'] - s['f']) >= P['long_seg']:
                s['hall'] = True
                hall[k].append([round(s['f'], 2), round(s['t'], 2), '(剔词后仅余碎片)'])
    A['hall'] = hall
    A['inword'] = inword

    # 0.1c 无VAD词表
    WT = sorted([dict(w, seg=s['i']) for s in V['TN']['segs'] if not s['hall'] for w in s['w']], key=lambda w: w['s'])
    WQ = sorted([dict(w, seg=s['i']) for s in V['QN']['segs'] if not s['hall'] for w in s['w']], key=lambda w: w['s'])
    mono = {'TN': sum(b['s'] < a['s'] for a, b in zip(WT, WT[1:])),
            'QN': sum(b['s'] < a['s'] for a, b in zip(WQ, WQ[1:]))}
    A['words'] = {'TN': len(WT), 'QN': len(WQ)}
    A['mono'] = mono
    if mono['TN'] and mono['QN']:
        A['time_mode'] = '两个无VAD版都不单调:全部改用VAD句级+字符比例,全部标"时间为估算"'

    # 1.2 底稿
    cand = []
    for k in ks:
        whole = any(is_hall_seg(s) for s in V[k]['segs'])
        cand.append((whole, chk[k]['loop'][1], 0 if k == 'TV' else 1, k))
    cand.sort()
    base = cand[0][3]
    A['base'] = base
    others = [k for k in ks if k != base]
    bw = [w['k'] for s in V[base]['segs'] for w in s['w']]
    A['base_sims'] = {k: round(sim(bw, [w['k'] for s in V[k]['segs'] if not s['hall'] for w in s['w']]), 4) for k in others}
    if min(A['base_sims'].values()) < 0.5:
        jdump(A, os.path.join(wdir(d), 'stop_0.5.json'))
        raise SystemExit('0.5 底稿相似度<0.5:%s。请检查文件。' % A['base_sims'])

    # 1.3 差异块
    B = [dict(w, seg=s['i']) for s in V[base]['segs'] for w in s['w']]
    Bk = [w['k'] for w in B]
    n = len(B)
    ALT = {k: [dict(w, seg=s['i'], sdur=s['t'] - s['f']) for s in V[k]['segs'] if not s['hall'] for w in s['w']]
           for k in others}
    maps, ivs = {}, []
    for k in others:
        ops = difflib.SequenceMatcher(None, Bk, [w['k'] for w in ALT[k]], autojunk=False).get_opcodes()
        L, R = [10 ** 9] * (n + 1), [-1] * (n + 1)
        for tag, i1, i2, j1, j2 in ops:
            if tag == 'equal':
                for q in range(i2 - i1 + 1):
                    L[i1 + q] = min(L[i1 + q], j1 + q)
                    R[i1 + q] = max(R[i1 + q], j1 + q)
            else:
                ivs.append((i1, i2))
                if i1 == i2:
                    L[i1] = min(L[i1], j1)
                    R[i1] = max(R[i1], j2)
                else:
                    L[i1] = min(L[i1], j1)
                    R[i1] = max(R[i1], j1)
                    L[i2] = min(L[i2], j2)
                    R[i2] = max(R[i2], j2)
        maps[k] = (L, R)
    ivs.sort()
    merged = []
    for a, b in ivs:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    blocks = []
    pref = ['TN', 'QN', 'QV', 'TV']
    for a, b in merged:
        bt = B[a:b]
        nb = nz([w['k'] for w in bt])
        alt = {}
        for k in others:
            L, R = maps[k]
            j1, j2 = L[a], R[b]
            if j1 > 10 ** 8 or j2 < 0 or j2 < j1:
                j1 = j2 = max(0, min(j1, j2)) if j2 >= 0 else 0
            alt[k] = ALT[k][j1:j2]
        na = {k: nz([w['k'] for w in alt[k]]) for k in others}
        eq = [k for k in others if na[k] == nb]
        if len(eq) == 3:
            continue
        seg = B[a]['seg'] if a < n else B[-1]['seg']
        t0 = V[base]['segs'][seg]['f']
        bp = round(sum(w['p'] for w in bt) / len(bt), 3) if bt else None
        blk = {'id': len(blocks) + 1, 'a': a, 'b': b, 'seg': seg, 't': round(t0, 2),
               'base_raw': ' '.join(w['raw'] for w in bt), 'base_p': bp,
               'alt_raw': {k: ' '.join(w['raw'] for w in alt[k]) for k in others},
               'alt_p': {k: (round(sum(w['p'] for w in alt[k]) / len(alt[k]), 3) if alt[k] else None) for k in others}}
        if eq:
            oth = [k for k in others if k not in eq]
            if len(eq) == 1 and len(oth) == 2 and na[oth[0]] == na[oth[1]]:
                blk['cat'] = '③'
                blk['A_by'] = [base] + eq
                blk['B_by'] = oth
                bk = [k for k in pref if k in oth][0]
                blk['B_raw'] = blk['alt_raw'][bk]
                blk['B_tok'] = [w['raw'] for w in alt[bk]]
                blk['indep'] = {'A': sorted({FAM[x] for x in blk['A_by']}), 'B': sorted({FAM[x] for x in oth})}
            else:
                blk['cat'] = '①'
        else:
            top, c = Counter(na.values()).most_common(1)[0]
            agree = [k for k in others if na[k] == top]
            if c >= 2:
                bk = [k for k in pref if k in agree][0]
                if top == '':
                    if c == 3 or (bp is not None and bp < P['lowconf']):
                        blk['cat'] = '误听' if (bp is not None and bp < P['mishear']) else '②'
                    else:
                        blk['cat'] = '④'
                        blk['why'] = '他版缺失但底稿置信度不低,不删'
                elif nb == '' and len(alt[bk]) >= 4 and any(
                        k in ('TN', 'QN') and alt[k] and max(w['sdur'] for w in alt[k]) > P['long_seg'] for k in agree):
                    blk['cat'] = '④'
                    blk['why'] = '来源句>12秒,不补入(1.3d)'
                else:
                    blk['cat'] = '②'
                blk['agree'] = agree
                blk['new_tok'] = [w['raw'] for w in alt[bk]]
                blk['new_raw'] = ' '.join(blk['new_tok'])
            else:
                blk['cat'] = '④'
        blocks.append(blk)

    # VAD 版词级时间校准:VAD 版的词级时间在"压缩时间轴"上(越往后偏差越大),但句级起止已映射回真实时间;
    # 句内词间间隔不变,所以把每句的词整体平移,使首词对齐该句真实起点,得到近似的真实词级时间。
    VW = []
    for sg in V[base]['segs']:
        if sg.get('hall') or not sg.get('w') or sg.get('first_tok') is None:
            continue
        sh = sg['f'] - sg['first_tok']
        # 只用"句长≈说话跨度"的句:句里有长静音(如 30 秒句里只说 4 秒)时,说话在句首还是句尾不确定,不校准
        if (sg['t'] - sg['f']) - (sg['w'][-1]['e'] - sg['w'][0]['s']) > P['vw_slack']:
            continue
        for w in sg['w']:
            VW.append({'raw': w['raw'], 'k': w['k'], 's': round(w['s'] + sh, 3), 'e': round(w['e'] + sh, 3), 'seg': sg['i']})
    st = {'files': files, 'base': base, 'others': others, 'A': A, 'VW': VW,
          'segs': {k: [{x: s[x] for x in ('i', 'f', 't', 'text', 'p', 'hall')} for s in V[k]['segs']] for k in V},
          'B': [{'raw': w['raw'], 'k': w['k'], 'p': w['p'], 'seg': w['seg']} for w in B],
          'WT': [{x: w[x] for x in ('raw', 'k', 's', 'e', 'seg')} for w in WT],
          'WQ': [{x: w[x] for x in ('raw', 'k', 's', 'e', 'seg')} for w in WQ],
          'blocks': blocks}
    wd = wdir(d)
    jdump(st, os.path.join(wd, 'state.json'))
    segs = V[base]['segs']

    def ctx(seg):
        return ' | '.join(segs[j]['text'] for j in range(max(0, seg - 1), min(len(segs), seg + 2)))

    dec = {'说明': '平票 choice 填 A/B/?;依次按 ①搭配语法 ②问答衔接 ③同段一致 ④证据独立性 ⑤词概率(差≥0.15才用) 判断,'
                 'reason 写清依据哪一步、另一方为何更差。没把握填 ?(字幕保留底稿并标橙红)。'
                 '有 pd/pd_vote/pd_counts 字段时:pd 是 Podlodka 在该处的写法;pd_counts=true(它和 turbo无VAD 不同且站到一方)才可作为④的独立证据,'
                 'pd_counts=false 时不要参考它;不得把 pd 的写法当作第三种写法写进字幕。'
                 'uncertain 的 infer 可选:各版都不通时给推断写法,用词须来自某一版,reason 写依据;不填则保留底稿并标橙红。',
           'ties': [{'id': b['id'], 'time': tm(b['t']), 'A': b['base_raw'], 'A_by': [NAME[x] for x in b['A_by']],
                     'B': b['B_raw'], 'B_by': [NAME[x] for x in b['B_by']], 'pA': b['base_p'],
                     'pB': {NAME[k]: b['alt_p'][k] for k in b['B_by']},
                     'indep': b['indep'], 'context': ctx(b['seg']), 'choice': '', 'reason': ''}
                    for b in blocks if b['cat'] == '③'],
           'uncertain': [{'id': b['id'], 'time': tm(b['t']), 'base': b['base_raw'],
                          'others': {NAME[k]: v for k, v in b['alt_raw'].items()}, 'context': ctx(b['seg']),
                          'infer': '', 'reason': ''} for b in blocks if b['cat'] == '④']}
    auto_ties(dec)
    pdf = detect_pd(d)
    if pdf:
        st['A']['pd'] = pd_annotate(dec, blocks, B, V[base]['segs'], pdf)
        st['PDW'] = pd_words(pdf)
        jdump(st, os.path.join(wd, 'state.json'))
    dp = os.path.join(wd, 'decisions.json')
    if os.path.exists(dp):
        old = jload(dp)
        oldt = {(x['time'], x['A'], x['B']): x for x in old.get('ties', [])}
        for x in dec['ties']:
            o = oldt.get((x['time'], x['A'], x['B']))
            if o:
                x['choice'], x['reason'] = o.get('choice', ''), o.get('reason', '')
    jdump(dec, dp)
    _tsv = lambda s: re.sub(r'[\t\r\n]+', ' ', str(s))
    with open(os.path.join(wd, 'ties_todo.tsv'), 'w', encoding='utf-8') as f:
        f.write('id\ttime\tA(底稿)\tA_by\tB\tB_by\tpA\tpB\tpd\tpd_counts\tcontext\n')
        for x in dec['ties']:
            if (x.get('choice') or '').strip():
                continue
            f.write('\t'.join(_tsv(v) for v in (
                x['id'], x['time'], x['A'] or '(无)', '/'.join(x['A_by']), x['B'] or '(无)', '/'.join(x['B_by']),
                x['pA'], ','.join('%s' % v for v in (x.get('pB') or {}).values()),
                (x.get('pd') or '(无)') if x.get('pd_counts') else '', x.get('pd_counts', ''), x['context'])) + '\n')
    open(os.path.join(wd, 'report_part1.md'), 'w', encoding='utf-8').write(report_part1(st))
    cc = Counter(b['cat'] for b in blocks)
    print('prep 完成。底稿=%s;差异块 %d(%s);平票 %d 块待判断;存疑 %d 块。'
          % (NAME[base], len(blocks), dict(cc), cc['③'], cc['④']))
    print('下一步:编辑 work/decisions.json 后运行 lines。')


def auto_ties(dec):
    """平票自动规则(单边多词/少词):一方只是比另一方多出若干词(插入或删除),按多出词的词概率决定。
    同一时间点的多个这类块视为一个整体,取其中最低词概率;最低≥0.5 保留多出的词,否则去掉。
    只处理这类块;最低词概率在 0.30–0.55 的灰区块和两边都有不同词的块(如 of/to)都留给模型按①–⑤判断。"""
    def kw(t):
        return [key(w) for w in (t or '').split() if key(w)]

    def sub(a, b):
        return any(b[i:i + len(a)] == a for i in range(len(b) - len(a) + 1))
    el = []
    for x in dec['ties']:
        a, b = kw(x['A']), kw(x['B'])
        if a == b:
            continue
        if len(b) > len(a) and sub(a, b):
            present, probs = 'B', list((x.get('pB') or {}).values())
        elif len(a) > len(b) and sub(b, a):
            present, probs = 'A', [x.get('pA')]
        else:
            continue
        if not probs or any(p is None for p in probs):
            continue
        el.append((x, present, probs))
    groups = {}
    for x, present, probs in el:
        groups.setdefault((x['time'], present), []).append((x, probs))
    n = 0
    for (tm_, present), items in groups.items():
        mn = min(p for _, probs in items for p in probs)
        if P['auto_lo'] <= mn < P['auto_p']:
            continue   # 词概率在灰区(0.3–0.55):区分不了"真有这个词"和"没有",交给模型按上下文判断
        keep = mn >= P['auto_p']
        ch = present if keep else ('B' if present == 'A' else 'A')
        ids = [x['id'] for x, _ in items]
        for x, probs in items:
            if (x.get('choice') or '').strip():
                continue
            x['choice'] = ch
            x['auto'] = True
            x['reason'] = ('自动规则:%s侧多出的词(同时间块%s)词概率最低 %.2f %s %.2f,%s多出的词。'
                           % ('A' if present == 'A' else 'B', ids, mn, '≥' if keep else '<', P['auto_p'] if keep else P['auto_lo'], '保留' if keep else '去掉'))
            n += 1
    return n


# ---------------------------------------------------------------- Podlodka 第五票(可选)
def detect_pd(d):
    """可选的第五个文件:文件名含 podlodka 的无VAD JSON(Whisper-Podlodka-Turbo)。没有就返回 None。"""
    fs = [f for f in sorted(glob.glob(os.path.join(d, '*.json'))) if 'podlodka' in os.path.basename(f).lower()]
    if len(fs) > 1:
        raise SystemExit('podlodka 文件不止一个:%s' % fs)
    return fs[0] if fs else None


_PD_NUM = {'zero': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4', 'five': '5', 'six': '6', 'seven': '7', 'eight': '8',
           'nine': '9', 'ten': '10', 'eleven': '11', 'twelve': '12', 'twenty': '20', 'thirty': '30', 'forty': '40', 'fifty': '50',
           'sixty': '60', 'seventy': '70', 'eighty': '80', 'ninety': '90', 'hundred': '100',
           'gonna': 'going', 'wanna': 'want', 'ok': 'okay', 'nah': 'no', 'yep': 'yes', 'yup': 'yes'}


def _nk(k):
    """投票前的归一:数字写法(sixty/60)、gonna/going 等只是写法不同,不算意见不同。"""
    return _PD_NUM.get(k, k)


def _pd_span(blk, B, PW, seg_end, ctx=6, pad=8.0, tol=1):
    """在 Podlodka 词表里找"紧挨块左边的底稿词"和"紧挨块右边的底稿词"两个锚点,返回两者之间的 Podlodka 词。
    锚点离块超过 tol 个词(说明 Podlodka 把这附近整句漏了或说法完全不同)就返回 None,不投票。"""
    a, b, t = blk['a'], blk['b'], blk['t']
    lo, hi = max(0, a - ctx), min(len(B), b + ctx)
    base = [_nk(B[i]['k']) for i in range(lo, hi)]
    pk = [_nk(k) for k, s in PW if t - pad <= s <= max(seg_end, t) + pad]
    sm = difflib.SequenceMatcher(None, base, pk, autojunk=False)
    ra, rb = a - lo, b - lo
    left = right = lb = rbx = None
    for m in sm.get_matching_blocks():
        for k in range(m.size):
            bi = m.a + k
            if bi < ra:
                left, lb = m.b + k, bi
            if bi >= rb and right is None:
                right, rbx = m.b + k, bi
    if left is None or right is None or right <= left:
        return None
    if ra - 1 - lb > tol or rbx - rb > tol:
        return None
    return pk[left + 1:right]


def _contig(x, seq):
    return bool(x) and any(seq[i:i + len(x)] == x for i in range(len(seq) - len(x) + 1))


def _pd_vote(A, Bt, seg):
    if seg is None:
        return '无法定位'
    if not A or not Bt:                      # 一方为空:看多出的词 Podlodka 有没有
        X, xs = (A, 'A') if A else (Bt, 'B')
        if _contig(X, seg):
            return xs
        if not seg:
            return 'B' if xs == 'A' else 'A'
        return '?'
    ca, cb = _contig(A, seg), _contig(Bt, seg)
    if ca and cb:
        return 'A' if len(A) > len(Bt) else ('B' if len(Bt) > len(A) else '?')
    if ca or cb:
        return 'A' if ca else 'B'
    ra = difflib.SequenceMatcher(None, seg, A).ratio()
    rb = difflib.SequenceMatcher(None, seg, Bt).ratio()
    return 'A' if ra > rb + 0.2 else ('B' if rb > ra + 0.2 else '?')


def pd_annotate(dec, blocks, B, base_segs, pdpath):
    """给每个平票块加 pd(Podlodka 写法)、pd_vote(A/B/?/无法定位)、pd_counts。
    Podlodka 是 turbo 微调来的,和 turbo无VAD 写法一样时不算独立证据(pd_counts=false);
    只有它和 turbo无VAD 意见不同、并站到某一方时才算一票(pd_counts=true)。
    只用于平票判断:不参与底稿、计时、补漏,所以它在静音段编出的句子不会进字幕。"""
    V = load_version(pdpath)
    nh = 0
    for s in V['segs']:
        s['hall'] = is_hall_seg(s)
        nh += s['hall']
    PW = [(w['k'], w['s']) for s in V['segs'] if not s['hall'] for w in s['w']]
    byid = {b['id']: b for b in blocks}
    toks = lambda raw: [_nk(key(w)) for w in (raw or '').split() if key(w)]
    n_cnt = n_loc = 0
    for x in dec['ties']:
        blk = byid[x['id']]
        seg = _pd_span(blk, B, PW, base_segs[blk['seg']]['t'])
        ta, tb = toks(x['A']), toks(x['B'])
        v = '格式差异' if ta == tb else _pd_vote(ta, tb, seg)
        tside = 'A' if 'TN' in blk['A_by'] else 'B'
        x['pd'] = ' '.join(seg) if seg is not None else None
        x['pd_vote'] = v
        x['pd_counts'] = v in ('A', 'B') and v != tside
        n_cnt += x['pd_counts']
        n_loc += v not in ('无法定位', '格式差异')
    return {'file': os.path.basename(pdpath), 'segs': len(V['segs']), 'hall': nh, 'ties': len(dec['ties']),
            'located': n_loc, 'counts': n_cnt}


def pd_words(pdpath):
    """Podlodka 无VAD结果的词表(去掉整句幻听句),供"时间存疑条"做参照。"""
    V = load_version(pdpath)
    out = []
    for s in V['segs']:
        s['hall'] = is_hall_seg(s)
        if s['hall']:
            continue
        for w in s['w']:
            out.append({'raw': w['raw'], 'k': w['k'], 's': round(w['s'], 3), 'e': round(w['e'], 3), 'seg': s['i']})
    return out


def pd_time_ref(ln, PDW, near=20.0, tol=1.0):
    """给一条"时间存疑"的字幕找 Podlodka 的对应时间。只做参照,不改字幕时间。
    取匹配段里第 2 个词的时间(Podlodka 和别的版本一样,句首词常被拉回前面的静音,所以不用句首词)。
    返回 (结论, PD估计起点或None, PD−本条 秒数或None);结论:一致(差≤tol 秒)/不一致/找不到/句太短(<3词)。"""
    ew = words_of(ln['en'])
    if len(ew) < 3:
        return '句太短', None, None
    r = match(ew, PDW, -1, ln['s'] - near, ln['s'] + near)
    if not r:
        return '找不到', None, None
    if r['jl'] - r['jf'] >= 2:
        w, lead = PDW[r['jf'] + 1], r['lead'] + 1
    else:
        w, lead = PDW[r['jf']], r['lead']
    t = w['s'] - 0.3 * lead
    d = t - ln['s']
    return ('一致' if abs(d) <= tol else '不一致'), round(t, 2), round(d, 2)


def tail_dur(en):
    """按字数估一句话说多久(和 2.4a 最短时长同一个量级):每字符 0.067 秒,至少 0.6 秒。"""
    return max(0.6, 0.067 * len(en))


def adopt_tail_backproject(lines, PDW, tol=1.5, max_later=8.0, max_earlier=1.0, max_gap=5.0):
    """对"时间不确定"的条(估算/部分匹配/VAD校准):用下一条的起点往回推本条的起点
    (回推起点 = 下一条起点 − 0.1 − 估计时长)。同时满足下面四条才采用,否则只提示不改:
      1) 有 Podlodka 词表,且 PD 能给出本条的起点估计;
      2) PD 估计与回推相差 ≤ tol 秒(两个独立办法互相印证);
      3) 回推 − 现在起点 在 [-max_earlier, +max_later] 秒内;
      4) 本条结束到下一条起点的间隔 ≤ max_gap 秒,下一条存在。
    从最后一条往前处理(下一条若已被采用,本条用它的新起点)。采用后本条结束 = 下一条起点 − 0.1,
    并把前一条的结束缩到本条起点之前,不产生重叠。返回被采用的条的列表。"""
    adopted = []
    for i in range(len(lines) - 1, -1, -1):
        ln = lines[i]
        if ln.get('mode') == 'locate' or not (ln['est'] or ln.get('mode') in ('partial', 'vadcal')):
            continue
        if PDW and 'pdref' not in ln:
            ln['pdref'] = pd_time_ref(ln, PDW)
        if not PDW or i + 1 >= len(lines):
            continue
        v_, t_, d_ = ln['pdref']
        if t_ is None:
            continue
        nx = lines[i + 1]
        rev = nx['s'] - 0.1 - tail_dur(ln['en'])
        if abs(t_ - rev) > tol:
            continue
        if not (-max_earlier <= rev - ln['s'] <= max_later):
            continue
        if nx['s'] - ln['e'] > max_gap:
            continue
        prev = lines[i - 1] if i else None
        if prev is not None and rev < prev['s'] + 0.3:
            continue
        old = ln['s']
        ln['tail_old'] = (old, ln['e'])
        ln['s'] = round(rev, 3)
        ln['e'] = round(nx['s'] - 0.1, 3)
        ln['ws'] = None                      # 起点不再是词级匹配得来的,不参与"起点偏移/抽查/交叉核对"自检
        if prev is not None and prev['e'] > ln['s'] - 0.02:
            prev['e'] = ln['s'] - 0.02
        ln['tail_adopted'] = True
        adopted.append(ln)
    return list(reversed(adopted))


# ---------------------------------------------------------------- 长间隙拆分
def split_gap_lines(st, lines, min_dur=20.0, min_gap=8.0, tol=1.5, min_words=3):
    """Whisper 把相隔很远的两句话连成一条(VAD 长段里),整条只能估算时间。
    对"整条在一个≥20秒VAD段内、时间靠估算/部分匹配"的条,找句号处或 and/but 处的拆分点:
    后半句在 turbo无VAD / q8无VAD / Podlodka 里至少两个版本匹配到、起点聚在 tol 秒内、
    且比段首晚 ≥min_gap 秒,并且只有一个拆分点满足,才拆成两条(拆分后两条各自重新计时,仍标橙红)。
    拆在 and/but 处时这个连词会被去掉(note 里写明)。返回已拆的 [(原句, 前半, 后半, 后半起点)]。"""
    segs = st['segs'][st['base']]
    srcs = [('turbo无VAD', st['WT']), ('q8无VAD', st['WQ'])]
    if st.get('PDW'):
        srcs.append(('Podlodka', st['PDW']))
    out, res = [], []
    for ln in lines:
        done = False
        if ln.get('segs') and ln['segs'][0] == ln['segs'][1] and (ln.get('est') or ln.get('mode') in ('partial', 'vadcal')):
            sg = segs[ln['segs'][0]]
            toks = ln['en'].split()
            if sg['t'] - sg['f'] >= min_dur and len(toks) >= 2 * min_words:
                cands = []
                for k in range(min_words, len(toks) - min_words + 1):
                    conj = toks[k].lower().strip(',.') in ('and', 'but')
                    if not (conj or re.search(r'[.?!]["\')]*$', toks[k - 1])):
                        continue
                    first, second = toks[:k], (toks[k + 1:] if conj else toks[k:])
                    if len(words_of(' '.join(first))) < min_words or len(words_of(' '.join(second))) < min_words:
                        continue
                    ew2 = words_of(' '.join(second))
                    sig = []
                    for name, Wd in srcs:
                        r = match(ew2, Wd, -1, sg['f'], sg['t'])
                        if r and Wd[r['jf']]['s'] - sg['f'] >= min_gap:
                            sig.append((Wd[r['jf']]['s'], name))
                    sig.sort()
                    ok = [x for x in sig if sum(1 for y in sig if abs(y[0] - x[0]) <= tol and y[1] != x[1]) >= 1]
                    if len({x[1] for x in ok}) >= 2:
                        cands.append((k, conj, first, second, ok[0][0]))
                if len(cands) == 1:
                    k, conj, first, second, t0 = cands[0]
                    f1 = ' '.join(first).rstrip(' ,;:')
                    if not re.search(r'[.?!]["\')]*$', f1):
                        f1 += '.'
                    s2 = ' '.join(second)
                    s2 = s2[:1].upper() + s2[1:]
                    a, b = dict(ln), dict(ln)
                    a['en'], b['en'] = f1, s2
                    for x in (a, b):
                        x['flag'] = 'D'
                        x['en0'] = x['en']
                        x['note'] = '存疑·他版:长间隙拆分(原句「%s」在VAD长段内,后半句多版无VAD词位置在%s)' % (ln['en'], tm(t0)) + \
                                    ('(拆分处去掉了连词 %s)' % toks[k] if conj else '')
                    out += [a, b]
                    res.append((ln['en'], f1, s2, t0))
                    done = True
        if not done:
            out.append(ln)
    return out, res


# ---------------------------------------------------------------- 补漏并入 / 长VAD句里的估算条定位
def _weq(a, b):
    return a == b or a.startswith(b + "'") or b.startswith(a + "'")


def merge_gap_into_lines(lines, added):
    """补漏句其实是某条现有字幕的"完整版"(现有字幕的词正好是补漏句的句尾或句首,允许 you/you've 这类缩写差别)
    且时间相邻 → 把现有那条并入补漏句,不再多出一条重复的字幕。只处理没有平票块、没有改词标记的普通条。"""
    out = []
    for a in added:
        ew = words_of(a['en'])
        f, t = a['win']
        for ln in list(lines):
            if ln.get('blocks') or ln.get('ties') or ln.get('flag') in ('C', 'D') or ln.get('e') is None:
                continue
            ex = words_of(ln['en'])
            n = len(ex)
            if n < 2 or n >= len(ew):
                continue
            suf, pre = ew[-n:], ew[:n]

            def close(x):
                miss = sum(1 for p, q in zip(x, ex) if not _weq(p, q))
                return miss == 0 or (n >= 3 and miss == 1)
            tail = close(suf) and abs(ln['e'] - t) <= 3.0 and ln['s'] <= t + 3.0
            head = close(pre) and abs(ln['s'] - f) <= 3.0 and ln['e'] >= f - 1.0
            if not (tail or head):
                continue
            lines.remove(ln)
            a['win'] = [min(f, ln['s']), max(t, ln['e'])]
            a['note'] += ';已并入原有字幕「%s」(原 %s)' % (ln['en'], tm(ln['s']))
            out.append((a['en'], ln['en'], ln['s']))
            break
    return out


def locate_in_long_vad(st, lines, PDW=None, min_dur=20.0, max_words=6, tol=1.5):
    """估算条落在"≥20秒、≤6词"的 VAD 长句里时,估算位置(句首)很不可靠。
    在这个窗口里收集 turbo无VAD / q8无VAD / Podlodka 的词(不含各自句子的第一个词——第一个词常被拉回静音;
    也不含已被别的字幕占用的时间),如果至少两个不同版本的词起点落在 tol 秒内,说明那里有声音,就把本条放到那里。
    不满足就不改时间,只把各版本在窗口内的位置写进备注。返回 (已定位的条, 只提示的条)。"""
    segs = st['segs'][st['base']]
    srcs = [('turbo无VAD', st['WT']), ('q8无VAD', st['WQ'])]
    if PDW:
        srcs.append(('Podlodka', PDW))
    done, hinted = [], []
    for i, ln in enumerate(lines):
        if not ln['est'] or ln.get('mode') != 'est' or not ln.get('segs') or ln['segs'][0] != ln['segs'][1]:
            continue    # 只处理"完全没有词匹配"的估算条;因8秒封顶而估算的(mode=word)已有词匹配,不动
        sg = segs[ln['segs'][0]]
        if sg['t'] - sg['f'] < min_dur or len(words_of(sg['text'])) > max_words:
            continue
        busy = [(o['s'] - 0.3, o['e'] + 0.3) for o in lines if o is not ln and o.get('s') is not None and not o['est']
                and o['e'] >= sg['f'] and o['s'] <= sg['t']]
        sig = []
        for name, W in srcs:
            for k, w in enumerate(W):
                if not (sg['f'] <= w['s'] <= sg['t']):
                    continue
                if k == 0 or W[k - 1]['seg'] != w['seg']:
                    continue
                if any(a <= w['s'] <= b for a, b in busy):
                    continue
                sig.append((w['s'], name, w['raw']))
        sig.sort()
        clusters, a = [], 0
        while a < len(sig):
            g = [x for x in sig[a:] if x[0] - sig[a][0] <= tol]
            if len({x[1] for x in g}) >= 2:
                clusters.append(g)
                a += len(g)
            else:
                a += 1
        cpos = ' 和 '.join('%s(%s)' % (tm(g[0][0]), '/'.join(sorted({x[1] for x in g}))) for g in clusters)
        hint = '落在%.0f秒的VAD长句内,估算位置不可靠;窗口内至少两个版本词起点聚在一起的位置:%s' % (sg['t'] - sg['f'], cpos or '无')
        nxt = lines[i + 1] if i + 1 < len(lines) else None
        grp = clusters[0] if len(clusters) == 1 else None
        if len(clusters) > 1:
            hint += '(有多处,不自动定位,请对着视频确认)'
        if grp:
            s0 = round(grp[0][0] - 0.05, 3)
            if nxt is None or nxt['s'] > s0 + 0.3:
                ln['locate_old'] = (ln['s'], ln['e'])
                ln['s'] = s0
                ln['e'] = round(min(s0 + max(0.6, 0.067 * len(ln['en'])), (nxt['s'] - 0.02) if nxt else 1e9), 3)
                ln['est'] = False
                ln['mode'] = 'locate'
                ln['ws'] = None
                ln['lead'] = 0
                ln['locate_hint'] = hint + '。只有这一处,已按至少两个版本的词起点聚在%.1f秒内定位到 %s' % (tol, tm(s0))
                done.append(ln)
                continue
        ln['locate_hint'] = hint
        hinted.append(ln)
    return done, hinted


def report_part1(st):
    A, base = st['A'], st['base']
    L = ['# 字幕处理报告', '', '底稿=%s。时间主源=turbo无VAD词级,备用=q8无VAD词级。全部数字由 sub_pipe.py 实测。' % NAME[base], '',
         '## A 版本对比与预检', '', '| 版本 | 文件 | 条数 | 低置信 | >8秒 | ≥20秒 | 两种算法一致 | 条数=len |', '|---|---|---|---|---|---|---|---|']
    for k in ('TV', 'TN', 'QV', 'QN'):
        c = A['chk'][k]
        L.append('| %s | %s | %d | %d | %d | %d | %s | %s |' % (NAME[k], A['files'][k], *c['loop'],
                 '是' if c['same'] else '否', '是' if c['len_ok'] else '否'))
    L.append('')
    L.append('- 非法字节:' + ';'.join('%s %s' % (NAME[k], A['chk'][k]['bad'] or 0) for k in A['chk']))
    L.append('- 6个词序列相似度:' + ';'.join('%s %.3f' % (p.replace('TV', 'turbo+VAD').replace('TN', 'turbo无VAD')
                                                       .replace('QV', 'q8+VAD').replace('QN', 'q8无VAD'), v)
                                            for p, v in A['sims'].items()) + ';末句结束时间相差 %.1f%%' % (A['end_spread'] * 100))
    L.append('- 底稿与其余三版相似度:' + ';'.join('%s %.3f' % (NAME[k], v) for k, v in A['base_sims'].items()))
    if A.get('pd'):
        p = A['pd']
        L.append('- 第五票 Podlodka(%s):只用于平票判断,不参与底稿/计时/补漏。平票 %d 块,能定位 %d 块,其中和 turbo无VAD 意见不同而算票 %d 块(本文件自带幻听句 %d 条已忽略)' %
                 (p['file'], p['ties'], p['located'], p['counts'], p['hall']))
    for k, v in A['drift'].items():
        L.append('- %s 句级与首词时间差:首句%.1fs→中位%.1fs→末句%.1fs,%d/%d句>1s → VAD词级时间不用' %
                 (NAME[k], v['first'], v['mid'], v['last'], v['gt1'], v['n']))
    L.append('- 无VAD词表:turbo无VAD %d词、q8无VAD %d词,单调违规 %d / %d' %
             (A['words']['TN'], A['words']['QN'], A['mono']['TN'], A['mono']['QN']))
    for k in ('TN', 'QN'):
        L.append('- %s 删除的幻听句 %d 条:%s' % (NAME[k], len(A['hall'][k]),
                                          ';'.join('%s–%s %s' % (tm(a), tm(b), t) for a, b, t in A['hall'][k])))
    L.append('- 句内剔除的幻听词 %d 处:%s' % (len(A['inword']), ';'.join('%s@%s %s' % (v, tm(t), w) for v, t, w in A['inword']) or '无'))
    if A.get('time_mode'):
        L.append('- **' + A['time_mode'] + '**')
    blocks = st['blocks']
    cc = Counter(b['cat'] for b in blocks)
    L += ['', '## B 合并记录', '',
          '差异块总数 %d:①保留底稿 %d / ②采纳 %d / ③平票 %d / ④存疑 %d / 误听删除 %d(合计 %d)。'
          % (len(blocks), cc['①'], cc['②'], cc['③'], cc['④'], cc['误听'], sum(cc.values())), '',
          '| # | 时间 | 类别 | 底稿 | %s | %s | %s | 处理 |' % tuple(NAME[k] for k in st['others']), '|---|---|---|---|---|---|---|---|']
    for b in blocks:
        how = {'①': '保留底稿', '②': '采纳:' + b.get('new_raw', '') if b.get('new_raw') else '采纳(删除)',
               '③': '平票,见 decisions', '④': '保留底稿,橙红存疑' + ('(' + b['why'] + ')' if b.get('why') else ''),
               '误听': '删除(底稿独有低置信)'}[b['cat']]
        L.append('| %d | %s | %s | %s | %s | %s | %s | %s |' % (b['id'], tm(b['t']), b['cat'], b['base_raw'] or '—',
                 *[b['alt_raw'][k] or '—' for k in st['others']], how))
    return '\n'.join(L) + '\n'


# ---------------------------------------------------------------- 第2步
def build_stream(st, dec):
    B, blocks = st['B'], st['blocks']
    ties = {x['id']: x for x in dec.get('ties', [])}
    unc = {x['id']: x for x in dec.get('uncertain', [])}
    allow = {}
    for b in blocks:
        allow[b['id']] = {key(w) for w in (b['base_raw'] + ' ' + ' '.join(b['alt_raw'].values())).split()}
    bya = {b['a']: b for b in blocks}
    out, i, n, log = [], 0, len(B), []

    def push_base(j, tag=None, blk=None):
        t = dict(raw=B[j]['raw'], seg=B[j]['seg'], bi=[j, j], tag=tag, blk=blk)
        out.append(t)

    def push_new(toks, b, tag):
        """替换/插入的词:按位置比例对应回底稿的词,继承其来源句(保证计时窗口和"原:"取对)。"""
        a0, b0 = b['a'], b['b']
        nb = b0 - a0
        for q, r in enumerate(toks):
            if nb > 0:
                j = a0 + min(nb - 1, int(q * nb / max(1, len(toks))))
                out.append(dict(raw=r, seg=B[j]['seg'], bi=[j, j], tag=tag, blk=b['id']))
            else:
                j = min(a0, len(B) - 1)
                out.append(dict(raw=r, seg=B[j]['seg'], bi=[j, j - 1] if a0 < len(B) else [j, j], tag=tag, blk=b['id']))

    while i <= n:
        b = bya.get(i)
        if b:
            seg = B[i]['seg'] if i < n else B[-1]['seg']
            rng = [b['a'], max(b['a'], b['b'] - 1)]
            cat = b['cat']
            if cat == '②' and b['b'] > b['a'] and b.get('new_tok') and \
                    sorted(key(w) for w in b['base_raw'].split() if key(w)) == sorted(key(w) for w in b['new_tok'] if key(w)):
                # 只是词序/大小写/标点不同(词完全一样):保留底稿,避免断句错乱(如 "out Possibly, yeah." / "Today.")
                log.append([b['id'], '仅词序不同,保留底稿', b['base_raw'] + ' → ' + ' '.join(b['new_tok'])])
                for j in range(b['a'], b['b']):
                    push_base(j)
            elif cat == '②' or cat == '误听':
                push_new(b.get('new_tok', []), b, 'C')
                if not b.get('new_tok'):
                    log.append([b['id'], '删除', b['base_raw']])
            elif cat == '③':
                ch = (ties.get(b['id'], {}).get('choice') or '').strip().upper()
                if ch == 'B':
                    push_new(b['B_tok'], b, 'C3')
                else:
                    for j in range(b['a'], b['b']):
                        push_base(j, 'D3' if ch != 'A' else 'A3', b['id'])
            elif cat == '④':
                inf = (unc.get(b['id'], {}).get('infer') or '').strip()
                if inf and all(key(w) in allow[b['id']] for w in inf.split() if key(w)):
                    push_new(inf.split(), b, 'DI')
                else:
                    if inf:
                        log.append([b['id'], '推断写法含四版都没有的词,未采用', inf])
                    for j in range(b['a'], b['b']):
                        push_base(j, 'D4', b['id'])
            else:
                for j in range(b['a'], b['b']):
                    push_base(j)
            if b['b'] > b['a']:
                i = b['b']
                continue
            if i == n:
                break
            push_base(i)
            i += 1
            continue
        if i == n:
            break
        push_base(i)
        i += 1

    smooth_splice(out, log)
    return out, log


PROPER = {'jack', 'julie', 'soho', 'thai', 'london', 'english', 'british', 'god', 'sunday', 'monday', 'tuesday',
          'wednesday', 'thursday', 'friday', 'saturday', 'january', 'february', 'march', 'april', 'may', 'june',
          'july', 'august', 'september', 'october', 'november', 'december'}
CTAGS = {'C', 'C3', 'DI'}


def smooth_splice(out, log):
    """拼接处的大小写/标点清理(只处理替换/插入词与底稿词的交界):
    ①插入词后面紧跟的底稿词若首字母大写、而前词没有句末标点 → 小写(专有名词/I 除外);
    ②前词以句号/问号结尾而后词小写(两者有一个是插入词)→ 去掉前词句末标点。"""
    for k in range(1, len(out)):
        a, b = out[k - 1], out[k]
        ca, cb = a['tag'] in CTAGS, b['tag'] in CTAGS
        if ca == cb:
            continue
        ar, br = a['raw'], b['raw']
        if ca and not cb and br[:1].isupper() and ar[-1:] not in '.?!…':
            w = re.sub(r"[^A-Za-z']", '', br).lower()
            if w not in PROPER and not re.fullmatch(r"i('(m|ve|ll|d))?", w):
                b['raw'] = br[0].lower() + br[1:]
                log.append(['平滑', '小写', ar + ' ' + br + ' → ' + b['raw']])
        elif ar[-1:] in '.?!' and br[:1].islower() and not re.match(r"i\b", br):
            a['raw'] = ar[:-1] if len(ar) > 1 else ar
            log.append(['平滑', '去句末标点', ar + ' ' + br + ' → ' + a['raw']])


def words_of(s):
    return [key(w) for w in s.split() if key(w)]


def is_resp(text):
    k = ' '.join(words_of(text))
    return k in RESP or (len(k.split()) <= 2 and all(w in RESP for w in k.split()))


def split_long(toks):
    text = ' '.join(t['raw'] for t in toks)
    if len(text) <= P['en_max'] or len(toks) < 4:
        return [toks]
    best, bi = None, None
    acc = 0
    for i, t in enumerate(toks[:-1]):
        acc += len(t['raw']) + 1
        if acc > P['en_max']:
            break
        score = abs(acc - len(text) / 2)
        if t['raw'].endswith((',', ';', ':', '—', '...', '…')) or toks[i + 1]['raw'].lower() in ('and', 'but', 'so', 'because', 'or'):
            score -= 18
        if acc < 12 or len(text) - acc < 12:
            score += 100
        if best is None or score < best:
            best, bi = score, i
    if bi is None:
        bi = len(toks) // 2 - 1
    return split_long(toks[:bi + 1]) + split_long(toks[bi + 1:])


def is_frag(text, first_char=None):
    """2.4f 碎片:≤2个词、非应答词,且没有句末标点或以小写字母开头。"""
    t = text.strip()
    nw = len(words_of(t))
    if nw > 2 or is_resp(t):
        return False
    c = (first_char if first_char is not None else t[:1])
    return (not re.search(r'[.?!…]["\')\]]*$', t)) or (c.isalpha() and c.islower())


def make_sentences(st, stream):
    segs = st['segs'][st['base']]
    sents, cur = [], []
    for t in stream:
        if cur:
            prev = cur[-1]
            gap = segs[t['seg']]['f'] - segs[prev['seg']]['t']
            if t['seg'] != prev['seg'] and gap > 2.0:
                sents.append(cur)
                cur = []
        cur.append(t)
        if re.search(r'[.?!…]["\')\]]*$', t['raw']):
            sents.append(cur)
            cur = []
    if cur:
        sents.append(cur)
    merged = []
    for s in sents:
        text = ' '.join(t['raw'] for t in s)
        if merged and is_frag(text):
            merged[-1] = merged[-1] + s
            continue
        merged.append(s)
    out = []
    for s in merged:
        parts = split_long(s)
        for j, pc in enumerate(parts):
            out.append((pc, j == 0, j == len(parts) - 1))
    return out


LOWER_MID = {'yeah', 'yes', 'no', 'okay', 'so', 'and', 'but', 'well', 'oh', 'then', 'now', 'because', 'probably',
             'maybe', "that's", 'this', 'they', 'there', "it's", 'it', 'or', 'come', 'just', "let's", 'what', 'the',
             'a', 'you', 'we', 'he', 'she', 'do', 'did', 'go', 'get', 'have', 'has', 'is', 'are', 'big', 'give', 'with'}


def clean_en(text, first=True, last=True):
    text = re.sub(r'\s+', ' ', text).strip().replace('{', '(').replace('}', ')')
    text = re.sub(r'\s+([,.?!;:])', r'\1', text)
    # 句中逗号后的常见词不大写(如 "Thank you, Yeah," → "Thank you, yeah,")
    def _lc(m):
        w = m.group(2)
        return m.group(1) + (w[0].lower() + w[1:] if w.lower() in LOWER_MID else w)
    text = re.sub(r"(?<=[^.?!…\s])(\s+)([A-Z][a-z']*)\b", _lc, text)
    if first and text and text[0].isalpha():
        text = text[0].upper() + text[1:]
    text = re.sub(r'\bi\b', 'I', text)
    text = re.sub(r"\bi'(m|ve|ll|d)\b", lambda m: "I'" + m.group(1), text)
    if last and text and text[-1] not in '.?!…—':
        text = text.rstrip(',;:') + '.'
    return text


def lines_from(st, dec):
    stream, log = build_stream(st, dec)
    B, base, blocks = st['B'], st['base'], {b['id']: b for b in st['blocks']}
    ties = {x['id']: x for x in dec.get('ties', [])}
    unc = {x['id']: x for x in dec.get('uncertain', [])}
    lines = []
    for s, first, last in make_sentences(st, stream):
        en = clean_en(' '.join(t['raw'] for t in s), first, last)
        if not words_of(en):
            continue
        tags = {t['tag'] for t in s if t['tag']}
        bids = sorted({t['blk'] for t in s if t['blk']})
        idx = sorted({j for t in s for j in range(t['bi'][0], t['bi'][1] + 1)})
        orig = clean_en(' '.join(B[j]['raw'] for j in range(idx[0], idx[-1] + 1)), first, last) if idx else ''
        flag, notes = '', []
        if tags & {'D3', 'D4', 'DI'}:
            flag = 'D'
        elif tags & {'C', 'C3'} and nz(words_of(orig)) != nz(words_of(en)):
            flag = 'C'
            if not words_of(orig):
                flag = ''   # 底稿没有这句(整句新增):琥珀小字没有真实原句可写,不标琥珀,记入日志
                log.append(['新增整句(无原句,不标琥珀)', en, ''])
        for bid in bids:
            b = blocks[bid]
            if b['cat'] == '③':
                ch = (ties.get(bid, {}).get('choice') or '').upper()
                if ch == 'B':
                    notes.append('另一方写法:%s: %s' % ('/'.join(NAME[x] for x in b['A_by']), b['base_raw'] or '(无)'))
                elif ch != 'A':
                    notes.append('平票:%s: %s / 另一方写法:%s: %s' % ('/'.join(NAME[x] for x in b['A_by']), b['base_raw'] or '(无)',
                                                              '/'.join(NAME[x] for x in b['B_by']), b['B_raw'] or '(无)'))
            elif b['cat'] == '④':
                o = ' / '.join('%s: %s' % (NAME[k], v or '(无)') for k, v in b['alt_raw'].items())
                if 'DI' in tags and unc.get(bid, {}).get('infer'):
                    notes.append('推断/单版支持(%s);底稿: %s / %s' % (unc[bid].get('reason', ''), b['base_raw'], o))
                else:
                    notes.append('底稿: %s / %s' % (b['base_raw'] or '(无)', o))
        if flag == 'C':
            note = '原:' + orig + ((' / ' + '; '.join(notes)) if notes else '')
        elif flag == 'D':
            note = '存疑·他版:' + '; '.join(notes)
        else:
            note = ''
        lines.append({'en': en, 'en0': en, 'zh': '', 'flag': flag, 'note': note, 'segs': [s[0]['seg'], s[-1]['seg']],
                      'blocks': bids, 'ties': [bid for bid in bids if blocks[bid]['cat'] == '③'],
                      'orig': orig})
    return lines, log


# ---------------------------------------------------------------- 计时
def window(st, ln):
    segs = st['segs'][st['base']]
    if ln.get('win') and ln.get('segs'):
        return min(ln['win'][0], segs[ln['segs'][0]]['f']), max(ln['win'][1], segs[ln['segs'][1]]['t'])
    if ln.get('win'):
        return ln['win'][0], ln['win'][1]
    return segs[ln['segs'][0]]['f'], segs[ln['segs'][1]]['t']


def match(ew, W, ptr, lo, hi):
    idxs = [k for k in range(ptr + 1, len(W)) if lo <= W[k]['s'] <= hi]
    if not idxs or not ew:
        return None
    ww = [W[k]['k'] for k in idxs]
    bl = [b for b in difflib.SequenceMatcher(None, ew, ww, autojunk=False).get_matching_blocks() if b.size]
    if not bl:
        return None
    cl, cur = [], [bl[0]]
    for b in bl[1:]:
        if b.b - (cur[-1].b + cur[-1].size) <= 3:
            cur.append(b)
        else:
            cl.append(cur)
            cur = [b]
    cl.append(cur)
    best = max(cl, key=lambda c: sum(b.size for b in c))
    m = sum(b.size for b in best)
    n = len(ew)
    if m < max(1, n * P['match']):
        return None
    a0, b0 = best[0].a, best[0].b
    a1, b1 = best[-1].a + best[-1].size - 1, best[-1].b + best[-1].size - 1
    return dict(m=m, n=n, lead=a0, trail=n - 1 - a1, jf=idxs[b0], jl=idxs[b1])


def match_part(ew, W, ptr, lo, hi):
    """整句匹配不上时,只拿前半或后半词(≥3词)去匹配;lead/trail 折算回整句。"""
    n = len(ew)
    if n < 6:
        return None
    h = (n + 1) // 2
    best = None
    for kind, part, off in (('pre', ew[:h], 0), ('suf', ew[n - h:], n - h)):
        r = match(part, W, ptr, lo, hi)
        if r:
            sc = r['m'] / r['n']
            if best is None or sc > best[0]:
                r = dict(r)
                if kind == 'pre':
                    r['trail'] += n - h
                else:
                    r['lead'] += off
                r['n'] = n
                best = (sc, r)
    return best[1] if best else None


def _time_once(st, lines):
    WT, WQ = st['WT'], st['WQ']
    VW = st.get('VW') or []
    only_est = bool(st['A'].get('time_mode'))
    ptr = {'T': -1, 'Q': -1, 'V': -1}
    for ln in lines:
        lo0, hi0 = window(st, ln)
        lo, hi = lo0 - P['win'], hi0 + P['win']
        ew = words_of(ln['en'])
        ln.update(mode='est', s=None, e=None, ws=None, lead=0, est=True, capped=False)
        if only_est:
            continue
        cands = []
        for src, W in (('T', WT), ('Q', WQ)):
            r = match(ew, W, ptr[src], lo, hi)
            if r:
                cands.append((r['m'] / r['n'], 1 if src == 'T' else 0, src, W, r))
        def _compact(c):
            """匹配分数相同时的第二判据:匹配到的这几个词平均每个不超过 0.8 秒(没有被静音摊开)才算"紧凑"。"""
            W_, r_ = c[3], c[4]
            return 1 if (W_[r_['jl']]['s'] - W_[r_['jf']]['s']) / max(1, r_['n']) <= 0.8 else 0
        cands.sort(key=lambda c: (c[0], _compact(c), c[1]), reverse=True)
        mode_of = lambda src: 'word' if src == 'T' else 'backup'
        if not cands:   # ① 整句匹配不上:试前半/后半部分匹配
            pc = []
            for src, W in (('T', WT), ('Q', WQ)):
                r = match_part(ew, W, ptr[src], lo, hi)
                if r:
                    pc.append((r['m'] / r['n'], 1 if src == 'T' else 0, src, W, r))
            pc.sort(key=lambda c: (c[0], c[1]), reverse=True)
            cands = pc[:1]
            mode_of = lambda src: 'partial'
        done = False
        for _, _, src, W, r in cands[:1]:
            if r:
                fw, lw = W[r['jf']], W[r['jl']]
                ln['s'] = fw['s'] - 0.3 * r['lead']
                ln['e'] = min(lw['e'], lw['s'] + 0.35 + 0.08 * len(lw['k'])) + 0.3 * r['trail']
                ln['ws'], ln['lead'], ln['est'] = fw['s'], r['lead'], False
                ln['mode'] = mode_of(src)
                ptr[src] = r['jl']
                o, OW = ('Q', WQ) if src == 'T' else ('T', WT)
                while ptr[o] + 1 < len(OW) and OW[ptr[o] + 1]['s'] < lw['s']:
                    ptr[o] += 1
                done = True
                break
        rv = match(ew, VW, ptr['V'], lo, hi) if VW else None
        ln['_vw'] = None
        if rv:
            fwv, lwv = VW[rv['jf']], VW[rv['jl']]
            ln['_vw'] = (fwv['s'] - 0.3 * rv['lead'], min(lwv['e'], lwv['s'] + 0.35 + 0.08 * len(lwv['k'])) + 0.3 * rv['trail'],
                         fwv['s'], rv['lead'], rv['jl'])
        if not done and VW:   # ② 无VAD词级都匹配不上:用 VAD 版校准后的词级时间
            r = rv
            if r:
                fw, lw = VW[r['jf']], VW[r['jl']]
                ln['s'] = fw['s'] - 0.3 * r['lead']
                ln['e'] = min(lw['e'], lw['s'] + 0.35 + 0.08 * len(lw['k'])) + 0.3 * r['trail']
                ln['ws'], ln['lead'], ln['est'] = fw['s'], r['lead'], False
                ln['mode'] = 'vadcal'
                ptr['V'] = r['jl']
    issues = {'mono': [], 'cap': [], 'short': [], 'tiny': [], 'longshort': []}
    # 2.4c 词级条超8秒封顶
    for i, ln in enumerate(lines):
        if not ln['est'] and ln['e'] - ln['s'] > P['maxdur']:
            v = ln.get('_vw')
            if v and v[1] - v[0] <= P['maxdur'] and ln['mode'] != 'vadcal':
                # 无VAD词级匹配跨度>8秒(多半匹到了两处):改用 VAD 校准后的词级时间,不再靠封顶估算
                ln['s'], ln['e'], ln['ws'], ln['lead'] = v[0], v[1], v[2], v[3]
                ln['mode'] = 'vadcal'
                continue
            ln['s'] = ln['e'] - (1.2 + 0.45 * len(words_of(ln['en'])))
            lo0 = window(st, ln)[0]
            if ln['s'] < lo0 < ln['e'] - 0.6:   # 词时间被拉进静音时,起点不早于底稿VAD句级起点(兜底)
                ln['s'] = lo0
            ln['est'], ln['capped'] = True, True
            issues['cap'].append(i)
    # 2.3d 估算条:同窗口按字符比例,不早于前一条结束,不晚于后一条开始
    i = 0
    while i < len(lines):
        if lines[i]['s'] is not None:
            i += 1
            continue
        j = i
        while j < len(lines) and lines[j]['s'] is None and window(st, lines[j]) == window(st, lines[i]):
            j += 1
        lo, hi = window(st, lines[i])
        prev_e = max([lines[k]['e'] for k in range(i) if lines[k]['e'] is not None] or [0])
        nxt = [lines[k]['s'] for k in range(j, len(lines)) if lines[k]['s'] is not None]
        lo2 = max(lo, prev_e + 0.02)
        hi2 = min(hi, (nxt[0] - 0.02) if nxt else hi)
        if hi2 - lo2 < 0.4 * (j - i):
            hi2 = lo2 + max(0.6, 0.055 * sum(len(lines[k]['en']) for k in range(i, j)))
        tot = sum(len(lines[k]['en']) for k in range(i, j)) or 1
        t = lo2
        for k in range(i, j):
            dd = (hi2 - lo2) * len(lines[k]['en']) / tot
            cap = min(P['maxdur'], max(0.6, 0.055 * len(lines[k]['en'])) + 0.08 * len(lines[k]['en']))
            lines[k]['s'], lines[k]['e'] = t, t + min(dd, cap)
            t += dd
        i = j
    for i in range(1, len(lines)):
        if lines[i]['s'] < lines[i - 1]['s'] + 0.01:
            issues['mono'].append(i)
    # 2.4a 最短时长,不越过下一条起点
    for i, ln in enumerate(lines):
        mn = max(0.6, 0.055 * len(ln['en']))
        nxt = lines[i + 1]['s'] - 0.02 if i + 1 < len(lines) else 10 ** 9
        if ln['e'] - ln['s'] < mn:
            ln['e'] = max(ln['e'], min(ln['s'] + mn, nxt))
    # 2.4b/h 重叠:只缩短前条
    for i in range(1, len(lines)):
        if lines[i]['s'] < lines[i - 1]['e']:
            lines[i - 1]['e'] = lines[i]['s'] - 0.02
    for i, ln in enumerate(lines):
        dd = ln['e'] - ln['s']
        if dd < 0.3:
            issues['tiny'].append(i)
        elif dd < 0.4:
            (issues['short'] if is_resp(ln['en']) or len(words_of(ln['en'])) <= 2 else issues['tiny']).append(i)
        if len(ln['en']) > 30 and dd < 1.5:
            issues['longshort'].append(i)
    return issues


def _merge(a, b):
    """2.4d:<0.3秒碎段与相邻句合并。"""
    order = {'D': 3, 'P': 2, 'C': 1, '': 0}
    m = dict(a)
    m['en'] = (a['en'].rstrip() + ' ' + b['en'].lstrip()).strip()
    m['en0'] = m['en']
    m['zh'] = ((a.get('zh') or '') + (b.get('zh') or '')).strip()
    m['flag'] = max(a['flag'], b['flag'], key=lambda f: order[f])
    m['note'] = ' | '.join(x for x in (a['note'], b['note']) if x)
    m['orig'] = ' '.join(x for x in (a.get('orig', ''), b.get('orig', '')) if x)
    m['blocks'] = (a.get('blocks') or []) + (b.get('blocks') or [])
    m['ties'] = (a.get('ties') or []) + (b.get('ties') or [])
    if a.get('segs') and b.get('segs'):
        m['segs'] = [a['segs'][0], b['segs'][1]]
        m['win'] = None
    else:
        wa, wb = (a.get('win') or None), (b.get('win') or None)
        m['win'] = [min(x[0] for x in (wa, wb) if x), max(x[1] for x in (wa, wb) if x)] if (wa or wb) else None
        m['segs'] = a.get('segs') or b.get('segs')
    m['merged'] = (a.get('merged') or 0) + (b.get('merged') or 0) + 1
    return m


def timing(st, lines, allow_merge=True):
    for _ in range(8):
        issues = _time_once(st, lines)
        tiny = [i for i in issues['tiny'] if lines[i]['e'] - lines[i]['s'] < 0.3]
        if not allow_merge or not tiny:
            return issues
        i = tiny[0]
        if i + 1 < len(lines):
            lines[i:i + 2] = [_merge(lines[i], lines[i + 1])]
        elif i > 0:
            lines[i - 1:i + 1] = [_merge(lines[i - 1], lines[i])]
        else:
            return issues
    return _time_once(st, lines)


# ---------------------------------------------------------------- 补漏
def coverage(kw, lines, a, b):
    """候选句被已有字幕覆盖的程度:与附近单条或相邻两条的最长连续相同词串 / 候选词数。"""
    near = [words_of(ln['en']) for ln in lines if ln['e'] is not None and ln['e'] >= a and ln['s'] <= b]
    best = 0
    for i in range(len(near)):
        for txt in (near[i], near[i] + (near[i + 1] if i + 1 < len(near) else [])):
            sm = difflib.SequenceMatcher(None, kw, txt, autojunk=False)
            m = sm.find_longest_match(0, len(kw), 0, len(txt))
            best = max(best, m.size / len(kw) if kw else 1, sm.ratio() if len(txt) <= 2 * len(kw) + 4 else 0)
    return best if kw else 1


def gap_fill(st, lines):
    segs = st['segs']
    alltext = lambda a, b: [w for ln in lines if ln['e'] >= a and ln['s'] <= b for w in words_of(ln['en'])]
    gaps, added, single, ignored = [], [], [], []
    for i in range(1, len(lines)):
        g0, g1 = lines[i - 1]['e'], lines[i]['s']
        if g1 - g0 <= P['gap']:
            continue
        info = {'from': g0, 'to': g1, 'cand': []}
        for k, o in (('TN', 'QN'), ('QN', 'TN')):
            for s in segs[k]:
                if s['hall'] or not (g0 + 0.2 < s['f'] < g1 - 0.2):
                    continue
                kw = words_of(s['text'])
                if not kw:
                    continue
                cov = coverage(kw, lines, s['f'] - 10, s['t'] + 10)
                c = {'ver': NAME[k], 'f': s['f'], 't': s['t'], 'text': s['text']}
                if cov >= 0.6:
                    c['res'] = '已覆盖'
                elif s['t'] - s['f'] > P['long_seg']:
                    c['res'] = '忽略:超长段>12秒'
                elif HALL_RE.match(s['text']):
                    c['res'] = '忽略:幻听'
                elif len(kw) >= 4 and any(len(words_of(ln['en'])) >= 4 and sim(kw, words_of(ln['en'])) >= 0.85
                                          and abs(ln['s'] - s['f']) < P['dup_win'] for ln in lines):
                    c['res'] = '已覆盖:与现有字幕重复(同句话不重复补)'
                else:
                    mate = [x for x in segs[o] if not x['hall'] and x['t'] >= s['f'] - P['near'] and x['f'] <= s['t'] + P['near']
                            and sim(kw, words_of(x['text'])) >= 0.6]
                    if mate:
                        c['res'] = '补入(两版都有)'
                        c['mate'] = mate[0]['text']
                    else:
                        c['res'] = '单版:未补入,列D2(可由模型判断)'
                info['cand'].append(c)
        gaps.append(info)
    done = set()
    for g in gaps:
        for c in g['cand']:
            if c['res'].startswith('补入'):
                k = (round(c['f']), ' '.join(words_of(c['text'])[:3]))
                if any(abs(c['f'] - x[0]) < P['dedup_t'] and sim(words_of(c['text']), x[1]) >= 0.6 for x in done):
                    c['res'] = '已由另一版补入'
                    continue
                done.add((c['f'], tuple(words_of(c['text']))))
                added.append({'en': clean_en(c['text']), 'en0': clean_en(c['text']), 'zh': '', 'flag': 'P',
                              'note': '存疑·他版:补漏,%s: %s / 另一版: %s' % (c['ver'], c['text'], c.get('mate', '')),
                              'win': [c['f'], c['t']], 'segs': None, 'blocks': [], 'ties': [], 'orig': ''})
            elif c['res'].startswith('单版'):
                single.append(c)
            else:
                ignored.append(c)
    return gaps, added, single


def insert_lines(st, lines, added):
    if not added:
        return lines
    allx = lines + added
    allx.sort(key=lambda ln: (window(st, ln)[0] if ln.get('win') else (ln['s'] if ln.get('s') is not None else window(st, ln)[0])))
    return allx


def lines_cmd(d):
    wd = wdir(d)
    st = jload(os.path.join(wd, 'state.json'))
    dec = jload(os.path.join(wd, 'decisions.json'))
    empty = [x['id'] for x in dec['ties'] if (x.get('choice') or '').strip().upper() not in ('A', 'B', '?')]
    if empty:
        print('提醒:%d 个平票块没有填 choice,按 "?"(保留底稿、橙红)处理:%s' % (len(empty), empty[:20]))
    lines, log = lines_from(st, dec)
    timing(st, lines)
    gaps, added, single = gap_fill(st, lines)
    gap_merged = merge_gap_into_lines(lines, added)
    for new_, old_, s_ in gap_merged:
        log.append(['补漏并入', new_, '原有字幕「%s」(%s)并入' % (old_, tm(s_))])
    lines = insert_lines(st, lines, added)
    timing(st, lines)
    lines, gap_split = split_gap_lines(st, lines)
    if gap_split:
        for o_, f_, s_, t_ in gap_split:
            log.append(['长间隙拆分', o_, '拆成「%s」+「%s」,后半句无VAD词位置 %s' % (f_, s_, tm(t_))])
        timing(st, lines)
    for i, ln in enumerate(lines):
        ln['id'] = '%03d' % (i + 1)
    out = {'说明': '只需给每条填 zh(≤24字,忠实英文原意,露骨内容直译,听不清写（听不清）)。改 en 须有听写依据,并把 flag 设为 D、note 写依据。',
           'lines': [{x: ln.get(x) for x in ('id', 'en', 'zh', 'flag', 'note', 'segs', 'win', 'blocks', 'ties', 'orig', 'en0', 'merged')} for ln in lines],
           'gaps': gaps, 'single': single, 'log': log}
    jdump(out, os.path.join(wd, 'lines.json'))
    with open(os.path.join(wd, 'lines_todo.tsv'), 'w', encoding='utf-8') as f:
        for ln in lines:
            f.write('%s\t%s\n' % (ln['id'], re.sub(r'[\t\r\n]+', ' ', ln['en'])))
    print('lines 完成:%d 条(补漏 %d 条;单版候选 %d 条见 lines.json 的 single)。下一步:填 zh 后运行 build。'
          % (len(lines), len(added), len(single)))


# ---------------------------------------------------------------- 第3步
def lcs_pairs(A, Bx, thr=0.85):
    n, m = len(A), len(Bx)
    S = {}
    for i in range(n):
        for j in range(m):
            a, b = A[i][1], Bx[j][1]
            if len(a) < 2 or len(b) < 2 or abs(len(a) - len(b)) > 0.4 * max(len(a), len(b)):
                continue
            r = sim(a, b)
            if r > thr:
                S[(i, j)] = r
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            v = max(dp[i + 1][j], dp[i][j + 1])
            if (i, j) in S:
                v = max(v, 1 + dp[i + 1][j + 1])
            dp[i][j] = v
    i = j = 0
    out = []
    while i < n and j < m:
        if (i, j) in S and dp[i][j] == 1 + dp[i + 1][j + 1]:
            out.append((A[i], Bx[j]))
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return out


def _read_tsv(path, n):
    if not os.path.exists(path):
        raise SystemExit('找不到 %s' % path)
    rows = []
    for ln in open(path, encoding='utf-8-sig').read().splitlines():
        if not ln.strip():
            continue
        p = ln.split('\t', n - 1)
        if len(p) < n:
            p += [''] * (n - len(p))
        rows.append([x.strip() for x in p])
    return rows


def ties_cmd(d):
    """回填 ties_fill.tsv(id<TAB>choice<TAB>reason)到 decisions.json;自动块和已填块不覆盖。"""
    wd = wdir(d)
    dp = os.path.join(wd, 'decisions.json')
    dec = jload(dp)
    by = {str(x['id']): x for x in dec['ties']}
    ok = skip = 0
    bad = []
    for i, ch, rs in _read_tsv(os.path.join(wd, 'ties_fill.tsv'), 3):
        if i == 'id':
            continue
        x = by.get(i)
        if x is None or ch.upper() not in ('A', 'B', '?'):
            bad.append(i)
            continue
        if x.get('auto') or (x.get('choice') or '').strip():
            skip += 1
            continue
        x['choice'], x['reason'] = ch.upper(), rs
        ok += 1
    jdump(dec, dp)
    left = [x['id'] for x in dec['ties'] if not (x.get('choice') or '').strip()]
    print('ties 回填 %d 块;跳过(自动/已填)%d;无效行 %s;仍为空 %s' % (ok, skip, bad[:20], left[:20]))


def infer_cmd(d):
    wd = wdir(d)
    dp = os.path.join(wd, 'decisions.json')
    dec = jload(dp)
    by = {str(x['id']): x for x in dec['uncertain']}
    ok, bad = 0, []
    for i, inf, rs in _read_tsv(os.path.join(wd, 'infer_fill.tsv'), 3):
        if i == 'id':
            continue
        if i not in by:
            bad.append(i)
            continue
        by[i]['infer'], by[i]['reason'] = inf, rs
        ok += 1
    jdump(dec, dp)
    print('infer 回填 %d 块;无效 id %s' % (ok, bad[:20]))


def zh_cmd(d):
    """回填 zh.tsv(id<TAB>zh)到 lines.json 的 zh 字段;只改 zh。"""
    wd = wdir(d)
    lp = os.path.join(wd, 'lines.json')
    LJ = jload(lp)
    by = {ln['id']: ln for ln in LJ['lines']}
    ok, bad = 0, []
    for i, zh in _read_tsv(os.path.join(wd, 'zh.tsv'), 2):
        if i not in by:
            bad.append(i)
            continue
        by[i]['zh'] = zh
        ok += 1
    jdump(LJ, lp)
    empty = [ln['id'] for ln in LJ['lines'] if not (ln.get('zh') or '').strip()]
    long_ = [ln['id'] for ln in LJ['lines'] if len(ln.get('zh') or '') > P['zh_max']]
    hard_ = [ln['id'] for ln in LJ['lines'] if len(ln.get('zh') or '') > P['zh_hard']]
    ratio_ = len(long_) / max(1, len(LJ['lines']))
    print('zh 回填 %d 条;无效 id %s;仍为空 %d %s;超%d字%s(占%.1f%%,超%.0f%%算未达标);超%d字(必须改写,否则 build 判未达标)%s' % (ok, bad[:20], len(empty), empty[:20], P['zh_max'], long_[:30], 100 * ratio_, 100 * P['zh_ratio'], P['zh_hard'], hard_[:30]))


def build_summary(R):
    """只打印需要处理/核对的部分(报告.md 仍完整)。"""
    txt = '\n'.join(R)
    i = txt.find('## 8 ')
    print(txt[i:] if i >= 0 else '')
    keys = ('- 部分匹配/VAD校准', '- 估算条清单', '- 已采用句尾回推', '- 长间隙拆分的条', '- 补漏并入原有字幕', '- 估算条落在')
    for ln in R:
        if ln.startswith(keys):
            print(ln)
        elif ln.startswith('- 时间存疑条的 Podlodka 参照'):
            bad = [x for x in re.split(r';', ln) if '不一致' in x]
            print('- PD 不一致条:' + (';'.join(bad) if bad else '无'))


def build_cmd(d):
    wd = wdir(d)
    st = jload(os.path.join(wd, 'state.json'))
    dec = jload(os.path.join(wd, 'decisions.json'))
    LJ = jload(os.path.join(wd, 'lines.json'))
    gap_merged_report = [x for x in LJ.get('log', []) if x and x[0] == '补漏并入']
    gap_split_report = [x for x in LJ.get('log', []) if x and x[0] == '长间隙拆分']
    lines = LJ['lines']
    nozh = [ln['id'] for ln in lines if not (ln.get('zh') or '').strip()]
    if nozh:
        raise SystemExit('有 %d 条 zh 为空,先翻译:%s' % (len(nozh), nozh[:30]))
    issues = timing(st, lines, allow_merge=False)
    located, loc_hinted = locate_in_long_vad(st, lines, st.get('PDW'))
    tail_adopted = adopt_tail_backproject(lines, st.get('PDW')) if st.get('PDW') else []
    base = st['base']
    changed = [ln['id'] for ln in lines if nz(words_of(ln['en'])) != nz(words_of(ln.get('en0') or ln['en'])) and ln['flag'] not in ('D', 'P')]
    # ---- ASS
    H = ['[Script Info]', 'Title: 中英双语', 'ScriptType: v4.00+', 'WrapStyle: 0', 'ScaledBorderAndShadow: yes',
         'PlayResX: 1920', 'PlayResY: 1080', '', '[V4+ Styles]',
         'Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, '
         'Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding',
         'Style: Default,Microsoft YaHei,54,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,3,1,2,60,60,50,1',
         '', '[Events]', 'Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text']
    for i, ln in enumerate(lines):
        en = ln['en'].replace('{', '(').replace('}', ')')
        zh = ln['zh'].replace('{', '(').replace('}', ')')
        flag = ln['flag']
        if (ln['est'] or ln.get('mode') in ('partial', 'vadcal', 'locate')) and flag in ('', 'C'):
            flag = 'D'
            why = {'partial': '只有部分词匹配上无VAD词级', 'vadcal': '无VAD词级匹配不上,用VAD版校准后的词级时间',
                   'locate': '估算条落在VAD长句内,按多版无VAD词位置定位'}.get(
                ln.get('mode') if not ln['est'] else '', '无词级匹配,按句级/字符比例估算')
            ln['note'] = ('存疑·他版:时间存疑(%s)' % why + (';' + ln['note'] if ln['note'] else ''))
            ln['timeflag'] = True
        if ln.get('locate_hint'):
            ln['note'] = (ln['note'] + ';' if ln['note'] else '') + ln['locate_hint']
        if st.get('PDW') and (ln['est'] or ln.get('mode') in ('partial', 'vadcal', 'locate')):   # 时间不确定的条(含已因别的原因标橙红的)
            if 'pdref' not in ln:
                ln['pdref'] = pd_time_ref(ln, st['PDW'])
            v_, t_, d_ = ln['pdref']
            ln['note'] = (ln['note'] + ';' if ln['note'] else '') + 'PD参照:' + (v_ if t_ is None else '%s(PD %s,%+.1fs)' % (v_, tm(t_), d_))
            if ln.get('tail_adopted'):
                ln['note'] += ';已采用句尾回推:原%s→新%s' % (tm(ln['tail_old'][0]), tm(ln['s']))
        ln['final_flag'] = flag
        if flag == 'C':
            l2 = r'{\fs40' + AMBER + '}' + en + r'{\r}'
        elif flag in ('D', 'P'):
            l2 = r'{\fs40' + RED + '}' + en + r'{\r}'
        else:
            l2 = r'{\fs40}' + en + r'{\r}'
        txt = r'{\fs54}' + zh + r'{\r}\N' + l2
        if flag in ('C', 'D', 'P'):
            txt += r'\N{\fs24' + GRAY + '}' + ln['note'].replace('{', '(').replace('}', ')') + r'{\r}'
        H.append('Dialogue: 0,%s,%s,Default,%03d,0,0,0,,%s' % (ass_t(ln['s']), ass_t(ln['e']), i + 1, txt))
    ap = os.path.join(d, '中英双语.ass')
    open(ap, 'wb').write(b'\xef\xbb\xbf' + ('\n'.join(H) + '\n').encode('utf-8'))
    # ---- 回读自检
    back = open(ap, 'rb').read()
    txt = back.decode('utf-8-sig')
    dl = [l for l in txt.splitlines() if l.startswith('Dialogue:')]
    fields_ok = all(len(l[10:].split(',', 9)) == 10 for l in dl)
    n_amber = sum(AMBER in l for l in dl)
    n_red = sum(RED in l for l in dl)
    C = [ln for ln in lines if ln['final_flag'] == 'C']
    D = [ln for ln in lines if ln['final_flag'] == 'D']
    Pp = [ln for ln in lines if ln['final_flag'] == 'P']
    bad_amber = [ln['id'] for ln in C if not ln['note'].startswith('原:') or len(ln['note']) < 4
                 or any(x in ln['note'] for x in ('底稿缺失', '多版一致采纳'))]
    same_amber = [ln['id'] for ln in C if nz(words_of(ln['orig'])) == nz(words_of(ln['en']))]
    overlap = sum(1 for a, b in zip(lines, lines[1:]) if b['s'] < a['e'] - 1e-6)
    multi = [ln['id'] for ln in lines if re.search(r'[.?!]\s+[A-Z]', ln['en']) and not ln.get('merged')]
    merged_ids = [ln['id'] for ln in lines if ln.get('merged')]
    frag = [ln['id'] for ln in lines if is_frag(ln['en'])]
    en_long = [ln['id'] for ln in lines if len(ln['en']) > P['en_max']]
    zh_long = [ln['id'] for ln in lines if len(ln['zh']) > P['zh_max']]
    zh_hard = [ln['id'] for ln in lines if len(ln['zh']) > P['zh_hard']]
    zh_ratio_bad = ['%d条/%d条=%.1f%%' % (len(zh_long), len(lines), 100 * len(zh_long) / max(1, len(lines)))] if len(zh_long) > P['zh_ratio'] * len(lines) else []
    gt8 = [ln['id'] for ln in lines if ln['e'] - ln['s'] > P['maxdur'] + 1e-6]
    est = [ln for ln in lines if ln['est']]
    blocks = {b['id']: b for b in st['blocks']}
    tie_bad = []
    for x in dec['ties']:
        ch = (x.get('choice') or '').upper()
        want = x['B'] if ch == 'B' else x['A']
        holder = [ln for ln in lines if x['id'] in (ln.get('ties') or [])]
        if want and holder and nz(words_of(want)) not in nz(words_of(' '.join(ln['en'] for ln in holder))):
            tie_bad.append(x['id'])
    # 平票必须填 choice(A/B/?)且 reason 不得为空或过短
    tie_noreason = [x['id'] for x in dec['ties']
                    if (x.get('choice') or '').strip().upper() not in ('A', 'B', '?')
                    or len((x.get('reason') or '').strip()) < 10]
    hall_lines = []
    tn = [w for w in st['WT'] if w['k'] == 'thank']
    qn = [w for w in st['WQ'] if w['k'] == 'thank']
    for ln in lines:
        k = ' '.join(words_of(ln['en']))
        if re.search(r"\b(thank you|i'm sorry|thank you for watching)\b", k):
            sT = any(abs(w['s'] - ln['s']) < 5 for w in tn)
            sQ = any(abs(w['s'] - ln['s']) < 5 for w in qn)
            hall_lines.append([ln['id'], ln['en'], '两版' if (sT and sQ) else '单版或无'])
    rep = re.search(r'thank you thank you', ' '.join(' '.join(words_of(ln['en'])) for ln in lines))
    offs = [ln for ln in lines if not ln['est'] and ln['ws'] is not None and
            abs(ln['ws'] - ln['s']) > 0.3 * ln['lead'] + 0.3 + 1e-6]
    sysmis = 0
    run = 0
    for ln in lines:
        o = (ln['ws'] - ln['s']) if (ln['ws'] is not None and not ln['est']) else 0
        run = run + 1 if abs(o) > 1 else 0
        if run == 3:
            sysmis += 1
    random.seed(P['seed'])
    samp = sorted(random.sample(range(len(lines)), min(10, len(lines))))
    srows = []
    for i in samp:
        ln = lines[i]
        if ln['ws'] is None or ln['est']:
            srows.append((ln['id'], ln['en'][:40], None))
        else:
            srows.append((ln['id'], ln['en'][:40], round(ln['ws'] - ln['s'], 2)))
    serr = [abs(x[2]) for x in srows if x[2] is not None]
    # 交叉核对:同一条字幕在 turbo 和 q8 两个无VAD词表里各找一次(≥4词、都完整匹配),
    # 句首词和句末词的时间"都"差>2秒才算真错位(只看句首词会被"句首词起点落在静音开头"误导)。
    cross, cross_n, cross_skip = [], 0, 0
    for ln in lines:
        if ln['est'] or ln['ws'] is None or ln.get('mode') not in ('word', 'backup'):
            continue
        ew = words_of(ln['en'])
        if len(ew) < 4:
            continue
        W1, W2 = (st['WT'], st['WQ']) if ln['mode'] == 'word' else (st['WQ'], st['WT'])
        r1 = match(ew, W1, -1, ln['ws'] - 3, ln['ws'] + 3)
        r2 = match(ew, W2, -1, ln['ws'] - 4, ln['ws'] + 4)
        if not r1 or not r2 or r1['m'] < len(ew) or r2['m'] < len(ew):
            cross_skip += 1
            continue
        cross_n += 1
        d1 = W2[r2['jf']]['s'] - W1[r1['jf']]['s']
        d2 = W2[r2['jl']]['s'] - W1[r1['jl']]['s']
        if abs(d1) > 2.0 and abs(d2) > 2.0:
            cross.append('%s(首词%+.1fs/末词%+.1fs)' % (ln['id'], d1, d2))
    # 两无VAD起点差、两VAD配对
    def segl(k):
        return [(s['f'], words_of(s['text']), s['text']) for s in st['segs'][k] if not s['hall'] and words_of(s['text'])]
    pn = lcs_pairs(segl('TN'), segl('QN'))
    dn = [(a[0], b[0], a[2][:40]) for a, b in pn if abs(a[0] - b[0]) > 2]
    pv = lcs_pairs(segl('QV'), segl('TV'))
    pv = [(a, b) for a, b in pv if not (len(a[1]) <= 3 and abs(a[0] - b[0]) > 10)]
    dv = [(a[0], b[0], a[2][:40]) for a, b in pv if abs(a[0] - b[0]) > 2]
    # ---- 报告
    R = open(os.path.join(wd, 'report_part1.md'), encoding='utf-8').read().splitlines()
    R.insert(1, '')
    R.insert(2, '脚本版本:%s' % VERSION)
    cc = Counter(b['cat'] for b in st['blocks'])
    tie_n = Counter((x.get('choice') or '?').upper() or '?' for x in dec['ties'])
    has_pd = any('pd_vote' in x for x in dec['ties'])
    R += ['', '### 平票判断(③)', '']
    if has_pd:
        R += ['| # | 时间 | 写法A(底稿侧) | 写法B(另一侧) | Podlodka | 选择 | 依据 |', '|---|---|---|---|---|---|---|']
    else:
        R += ['| # | 时间 | 写法A(底稿侧) | 写法B(另一侧) | 选择 | 依据 |', '|---|---|---|---|---|---|']
    for x in dec['ties']:
        pdc = ''
        if has_pd:
            v = x.get('pd_vote', '')
            pdc = ('%s→%s' % (x.get('pd') or '(无)', v) if v not in ('无法定位', '格式差异') else v) + (' ✔算票' if x.get('pd_counts') else '(不算)')
            ch = (x.get('choice') or '').upper()
            if x.get('pd_counts') and ch in ('A', 'B') and ch != v:
                pdc += ' ⚠与选择不同'
            pdc = ' %s |' % pdc
        R.append('| %d | %s | %s(%s) | %s(%s) |%s %s | %s |' % (x['id'], x['time'], x['A'] or '(无)', '/'.join(x['A_by']),
                 x['B'] or '(无)', '/'.join(x['B_by']), pdc, (x.get('choice') or '?'), x.get('reason', '')))
    R += ['', '## C 英文修正(琥珀,%d 条)' % len(C), '', '| 条 | 时间 | 原文 | 修正 |', '|---|---|---|---|']
    for ln in C:
        R.append('| %s | %s | %s | %s |' % (ln['id'], tm(ln['s']), ln['orig'], ln['en']))
    R += ['', '## D 存疑(橙红,%d 条;另有补漏 %d 条)' % (len(D), len(Pp)), '', '| 条 | 时间 | 字幕 | 说明 |', '|---|---|---|---|']
    for ln in D + Pp:
        R.append('| %s | %s | %s | %s |' % (ln['id'], tm(ln['s']), ln['en'], ln['note']))
    R += ['', '### 平票待确认表', '', '| 时间 | 写法A | 写法B | 字幕采用 | 颜色 |', '|---|---|---|---|---|']
    for x in dec['ties']:
        ch = (x.get('choice') or '?').upper()
        holder = [ln for ln in lines if x['id'] in (ln.get('ties') or [])]
        col = {'C': '琥珀', 'D': '橙红', 'P': '橙红', '': '白'}.get(holder[0]['final_flag'] if holder else '', '—')
        R.append('| %s | %s(%s) | %s(%s) | %s | %s |' % (x['time'], x['A'] or '(无)', '/'.join(x['A_by']), x['B'] or '(无)',
                 '/'.join(x['B_by']), {'A': 'A', 'B': 'B'}.get(ch, 'A(存疑)'), col))
    R += ['', '### D2 单版候选(未补入,可人工判断)', '']
    for c in LJ.get('single', []):
        R.append('- %s %s:%s' % (tm(c['f']), c['ver'], c['text']))
    nword = sum(1 for ln in lines if ln['mode'] == 'word' and not ln['est'])
    nback = sum(1 for ln in lines if ln['mode'] == 'backup' and not ln['est'])
    npart = sum(1 for ln in lines if ln['mode'] == 'partial' and not ln['est'])
    nvad = sum(1 for ln in lines if ln['mode'] == 'vadcal' and not ln['est'])
    nloc = sum(1 for ln in lines if ln['mode'] == 'locate' and not ln['est'])
    R += ['', '## E 未解决问题', '',
          '- JSON 无说话人标记,按问答分条,快速问答处归属可能有误。时间未对照视频核对。',
          '- 对齐方式:词级 %d / 备用 %d / 部分匹配 %d / VAD校准 %d / 长句定位 %d / 估算 %d,合计 %d(=总条数 %d);估算占比 %.1f%%。' %
          (nword, nback, npart, nvad, nloc, len(est), nword + nback + npart + nvad + nloc + len(est), len(lines), 100 * len(est) / len(lines)),
          '- 部分匹配/VAD校准/长句定位条(橙红"时间存疑",时间比估算更可靠但仍需核对):' + (';'.join('#%s %s %s' % (ln['id'], tm(ln['s']), ln['en'][:30]) for ln in lines if ln['mode'] in ('partial', 'vadcal', 'locate') and not ln['est']) or '无'),
          '- 估算条清单(橙红"时间存疑"):' + (';'.join('#%s %s %s' % (ln['id'], tm(ln['s']), ln['en'][:30]) for ln in est) or '无'),
          ('- 时间存疑条的 Podlodka 参照(只做参照,不改时间;一致=PD 与本条差≤1秒,不一致需你核对;句<3词或找不到不判):' +
           (';'.join('#%s %s %s' % (ln['id'], tm(ln['s']), ln['pdref'][0] if ln['pdref'][1] is None else '%s(%+.1fs)' % (ln['pdref'][0], ln['pdref'][2]))
                     for ln in lines if ln.get('pdref')) or '无'))
          if any(ln.get('pdref') for ln in lines) else '- 时间存疑条的 Podlodka 参照:未提供 podlodka 文件',
          '- 已采用句尾回推的条(PD 参照与回推相差≤1.5秒,回推不早于原起点1秒、不晚于8秒;时间已改,仍橙红,请核对):' +
          (';'.join('#%s %s→%s %s' % (ln['id'], tm(ln['tail_old'][0]), tm(ln['s']), ln['en'][:24]) for ln in tail_adopted) or '无'),
          '- 补漏并入原有字幕的条(补漏句是现有字幕的完整版,已合并成一条,不再重复):' +
          (';'.join('「%s」← %s' % (x[1][:40], x[2]) for x in gap_merged_report) or '无'),
          '- 长间隙拆分的条(Whisper 把相隔很远的两句连成一条,已按多版无VAD词位置拆成两条,仍橙红,请核对):' +
          (';'.join('「%s」→ %s' % (x[1][:40], x[2]) for x in gap_split_report) or '无'),
          '- 估算条落在 VAD 长句内而未能定位的条(位置不可靠,各版发声位置见备注):' + (';'.join('#%s %s %s' % (ln['id'], tm(ln['s']), ln['en'][:24]) for ln in loc_hinted) or '无'),
          '- 2.4d 因<0.3秒与相邻句合并的条(一条多句例外):' + (','.join(merged_ids) or '无'),
          '- >8秒封顶条(脚本补充:封顶后起点不早于底稿VAD句级起点):' + (','.join(lines[i]['id'] for i in issues['cap']) or '无'),
          '- 0.3~0.4秒条(单字应答):' + (','.join(lines[i]['id'] for i in issues['short']) or '无'),
          '- 长句时长<1.5秒(匹配正确保留):' + (','.join('%s(%.2fs)' % (lines[i]['id'], lines[i]['e'] - lines[i]['s'])
                                                    for i in issues['longshort']) or '无'),
          '- 两个无VAD模型对同一条的词时间差>2秒(句首词、句末词都差,需核对;可核对%d条[≥4词且两边完整匹配],其余%d条无法核对):' % (cross_n, cross_skip) + (','.join(cross) or '无'),
          '- 两无VAD版同句起点差>2秒(配对%d,%d处):' % (len(pn), len(dn)) + ';'.join('T%s/Q%s %s' % (tm(a), tm(b), t) for a, b, t in dn),
          '- q8+VAD与turbo+VAD配对%d,起点差>2秒%d处,最大偏差%.1fs:' % (len(pv), len(dv), max([abs(a - b) for a, b, _ in dv] or [0]))
          + ';'.join('Q%s/T%s %s' % (tm(a), tm(b), t) for a, b, t in dv),
          '', '### 补漏(第6步)', '']
    nc = sum(len(g['cand']) for g in LJ['gaps'])
    nadd = sum(1 for g in LJ['gaps'] for c in g['cand'] if c['res'].startswith('补入'))
    R.append('>8秒空白 %d 处;候选 %d,补入 %d,其余 %d。' % (len(LJ['gaps']), nc, nadd, nc - nadd))
    for g in LJ['gaps']:
        R.append('- %s–%s(%.1fs):无VAD非幻听文字 %d 条' % (tm(g['from']), tm(g['to']), g['to'] - g['from'], len(g['cand'])) +
                 ''.join('\n  - %s %s「%s」→ %s' % (c['ver'], tm(c['f']), c['text'][:50], c['res']) for c in g['cand']))
    R += ['', '## 8 交付前自检(实测值)', '', '| 项目 | 实测 | 要求 |', '|---|---|---|']
    chk = [('0.4 两种算法一致/条数=len', all(v['same'] and v['len_ok'] for v in st['A']['chk'].values()), '是'),
           ('0.4 最小相似度', min(st['A']['sims'].values()), '≥0.5'),
           ('0.5 底稿相似度最小值', min(st['A']['base_sims'].values()), '≥0.5'),
           ('字幕条数/Dialogue行数', '%d/%d' % (len(lines), len(dl)), '相等'),
           ('每行字段数=10', fields_ok, '是'), ('[Events]出现次数', txt.count('[Events]'), 1),
           ('琥珀条数=C', '%d=%d' % (n_amber, len(C)), '相等'),
           ('橙红条数=D+补漏', '%d=%d+%d' % (n_red, len(D), len(Pp)), '相等'),
           ('琥珀小字占位/空', len(bad_amber), 0), ('琥珀与底稿原句相同', len(same_amber), 0),
           ('平票选定写法与字幕不一致', len(tie_bad), 0),
           ('平票计数 A/B/?', '%d/%d/%d' % (tie_n.get('A', 0), tie_n.get('B', 0), len(dec['ties']) - tie_n.get('A', 0) - tie_n.get('B', 0)), '相加=%d' % len(dec['ties'])),
           ('差异块数 / (C+D)×2', '%d / %d' % (len(st['blocks']), 2 * (len(C) + len(D))), '前者≥后者'),
           ('重叠对数', overlap, 0), ('起点倒退', len(issues['mono']), 0),
           ('时长<0.3秒(或非应答<0.4)', len(issues['tiny']), 0), ('时长>8秒', len(gt8), 0),
           ('单词碎片条', len(frag), 0), ('一条多句', len(multi), 0),
           ('英文>85字符', len(en_long), 0), ('中文>24字条数(占比)', '%d(%.1f%%)' % (len(zh_long), 100 * len(zh_long) / max(1, len(lines))), '≤%.0f%%' % (100 * P['zh_ratio'])), ('中文>28字', len(zh_hard), 0),
           ('起点偏移超限(非估算)', len(offs), 0), ('系统性错位段', sysmis, 0),
           ('抽查最大误差(秒,%d条可比)' % len(serr), max(serr) if serr else '—', '≤1'),
           ('幻听词所在条', len(hall_lines), '逐条见下'), ('"thank you thank you"拼接', bool(rep), '否'),
           ('估算占比', '%.1f%%' % (100 * len(est) / len(lines)), '≤20%'),
           ('人工重匹配/放宽窗口/取消ptr', 0, 0)]
    for a, b, c in chk:
        R.append('| %s | %s | %s |' % (a, b, c))
    R += ['', '抽查(种子%d):' % P['seed'] + ';'.join('#%s %s' % (i, ('误差%+.2fs' % e) if e is not None else '估算条,无对应词,不计')
                                                for i, _, e in srows)]
    R += ['', '幻听词所在条:' + (';'.join('#%s %s(%s)' % tuple(x) for x in hall_lines) or '无')]
    _bad_zh = ('来了', '去了', '快来了', '涂满', '抹满', '杰克', '朱莉', '软两成', '软化')
    zh_bad = [ln['id'] for ln in lines if any(w in (ln.get('zh') or '') for w in _bad_zh)
              or (re.search(r'\b(come|coming|cum)\b', ln['en'], re.I) and re.search(r'soon|gonna|going to|can put it all over', ln['en'], re.I)
                  and not re.search(r'射|高潮', ln.get('zh') or ''))]
    probs = {k: v for k, v in [('译文疑似软化/人名译成中文', zh_bad), ('单词碎片', frag), ('一条多句', multi), ('英文超长', en_long), ('中文超过28字(必须改写)', zh_hard), ('中文超24字的条占比过高(必须改写压到5%以内)', zh_ratio_bad),
                               ('起点偏移超限', [ln['id'] for ln in offs]), ('平票不一致', tie_bad), ('平票理由为空或choice无效', tie_noreason), ('琥珀小字无效', bad_amber), ('改词未标存疑', changed),
                               ('极短条', [lines[i]['id'] for i in issues['tiny']]), ('起点倒退', [lines[i]['id'] for i in issues['mono']])] if v}
    if probs:
        R += ['', '**未达标项(需处理)**:' + ';'.join('%s %s' % (k, v[:15]) for k, v in probs.items())]
    if zh_long:
        R += ['', '**中文超过24字的条(25–28字只提示;超28字或占比超%.0f%%算未达标)**:' % (100 * P['zh_ratio']) + ','.join(zh_long[:60]) + '。意思必须译全,不为凑字数删内容;请逐条在回复里说明为什么压不下去(哪个意思舍不得删),并附英文原句供我核对。']
    R += ['', '说明:排版未在播放器里看过;没有 Microsoft YaHei 时播放器会换字体,大小可能略有差异。']
    open(os.path.join(d, '报告.md'), 'w', encoding='utf-8').write('\n'.join(R) + '\n')
    print('build 完成:%s(%d 条,琥珀 %d,橙红 %d)。报告:%s' % (ap, len(lines), n_amber, n_red, os.path.join(d, '报告.md')))
    if probs:
        print('未达标项:', {k: len(v) for k, v in probs.items()})
    build_summary(R)


if __name__ == '__main__':
    args = sys.argv[1:]
    CMDS = {'prep': prep, 'lines': lines_cmd, 'build': build_cmd, 'ties': ties_cmd, 'infer': infer_cmd, 'zh': zh_cmd}
    if len(args) != 2 or args[0] not in CMDS:
        print(__doc__)
        sys.exit(1)
    print('sub_pipe 版本:%s(自动平票灰区 %.2f–%.2f)' % (VERSION, P['auto_lo'], P['auto_p']))
    CMDS[args[0]](args[1])
