{"title": "数の表を一気に扱う：テンソル", "short": "テンソル", "subtitle": "for文を卒業して、420万マスの表を一瞬で計算する", "time": "60〜90分", "env": "cpu", "level": 2, "builds": "bigramモデルを「確率の表（行列）」として作り直し、損失計算を一瞬で終わらせる", "theory": ["ベクトル・行列・テンソルと「形（shape）」", "行ごとの合計とブロードキャスト", "one-hotベクトルと行列の掛け算（＝表の行を取り出す）", "行列の積の形のルール $(n \\times k)(k \\times m) = (n \\times m)$", "なぜGPUは速いのか（並列計算）"], "python": ["`torch.tensor` / `torch.zeros`", "`.shape` と `.dtype`", "インデックスとスライス（`N[i, j]`、`N[:, j]`）", "`sum(dim=…, keepdim=True)`", "`@`（行列の掛け算）", "`time` で計測"]}

:::goal
第5章では、Pythonのfor文で1文字ずつ確率を計算しました。それでも動きますが、これから作るモデルは**何百万回、何億回**も計算します。for文では日が暮れて、夜が明けて、また日が暮れます。この章では、たくさんの数をまとめて一気に計算する道具 **テンソル** を手に入れ、bigramモデルを「確率の表」として作り直します。
:::

:::review-bridge 第3章・第4〜5章とのつながり
- **第3章**：`out.logits.shape` が `[1, 6, 151936]` という3次元の「形」を持ち、`dim=-1` で最後の軸に沿って `softmax` をかけたことを見ました。
- **第4〜5章**：『こころ』の語彙2061文字から `stoi`（文字→番号）と bigram の回数表（2061×2061＝約420万マス）、スムージング定数 `k=0.01`、検証損失 `3.581` を作りました。

この章では、第3章でちらっと顔を出した **テンソル・`shape`・`dim`** の正体を完全に解き明かし、第4〜5章の bigram 確率表と損失計算を**for文なし・数行・一瞬**で動かせるように書き換えます！
:::

:::minato
テンソルって、名前がもう強そうです。
:::

:::sensei
名前はね。でも中身は「数を並べた箱」だ。1列に並べたらベクトル、表にしたら行列、それを何枚も重ねたら3次元のテンソル。HTMLの `<table>` が書けるキミなら、もう半分わかっている。
:::

## 準備

いつもの準備セルです（第5章と同じ）。今回は `torch` も使います。

```python
import re, math, time, urllib.request
from collections import Counter
import torch

def load_soseki(file_id="773_ruby_5968"):
    url = ("https://raw.githubusercontent.com/aozorahack/aozorabunko_text/0984f7dc18a2270bdfd2ff99bf14fd1b3ebb4f65/"
           f"cards/000148/files/{file_id}/{file_id}.txt")
    try:
        with urllib.request.urlopen(url, timeout=30) as res:
            text = res.read().decode("cp932")
    except Exception as e:
        raise RuntimeError(f"青空文庫の取得に失敗しました（時間をおいて再実行するか付録Eを参照）: {e}") from e
    text = text.split("-------------------------------------------------------")[2]
    text = text.split("底本：")[0]
    text = re.sub(r"《.*?》", "", text)
    text = re.sub(r"※?［＃.*?］", "", text)
    text = text.replace("｜", "").replace("\r\n", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

text = load_soseki()
chars = sorted(set(text))
V = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}
print("語彙の数：", V)
```

```output
語彙の数： 2061
```

:::python 辞書を1行で作る
`{ch: i for i, ch in enumerate(chars)}` は、第2章でfor文を使って作った `stoi` を1行で書いたものです（**辞書内包表記**）。やっていることは同じです。
:::

:::scaffold 理解のための最小コード：辞書内包表記 `{ch: i for i, ch in enumerate(chars)}`
| ステップ | 値（具体例） | 型 | 起きていること |
|---|---|---|---|
| 入力 | `chars = ['あ', 'い', 'う']` | `list` of `str` | `sorted(set(text))` で重複なし・順番固定のリスト |
| `enumerate(chars)` | `(0, 'あ'), (1, 'い'), (2, 'う')` | `(int, str)` の列 | 0始まりの番号 `i` と要素 `ch` を組にする |
| 出力 `stoi` | `{'あ': 0, 'い': 1, 'う': 2}` | `dict` (`str -> int`) | 文字をキー、番号を値にした辞書を一気に作る |
| 出力 `itos` | `{0: 'あ', 1: 'い', 2: 'う'}` | `dict` (`int -> str`) | キーと値を入れ替えて逆引き辞書を作る |

普通の `for` 文と完全に対応しています：
```python no-run
chars = ["あ", "い", "う"]
# 通常の for 文で書くと3行：
stoi_loop = {}
for i, ch in enumerate(chars):
    stoi_loop[ch] = i
# 辞書内包表記で書くと1行：
stoi = {ch: i for i, ch in enumerate(chars)}
print(stoi == stoi_loop, stoi)   # True {'あ': 0, 'い': 1, 'う': 2}
```
:::

:::exercise ch06-q01
:::

## テンソル入門：数を並べた箱

テンソルを作ってみましょう。

```python
a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([10.0, 20.0, 30.0])
print(a + b)
print(a * b)
print(a * 2)
print(a.sum())
```

```output
tensor([11., 22., 33.])
tensor([10., 40., 90.])
tensor([2., 4., 6.])
tensor(6.)
```

ポイントは、**for文を書いていないのに、全部の要素がいっぺんに計算されている**ことです。`a + b` は「同じ位置どうしを足す」、`a * 2` は「全部を2倍」。リストでやろうとすると、for文が必要でしたね。

次は2次元、つまり表です。

```python
M = torch.tensor([[1, 2, 3],
                  [4, 5, 6]])
print(M.shape)
print(M[0])       # 0行目
print(M[:, 1])    # 1列目（全部の行の、1番目）
print(M[1, 2])    # 1行目の2列目
```

```output
torch.Size([2, 3])
tensor([1, 2, 3])
tensor([2, 5])
tensor(6)
```

:::theory ベクトル・行列・テンソルと「形」
- 数を1列に並べたもの：**ベクトル**（vector）。`a` は長さ3のベクトル
- 数を表（縦×横）に並べたもの：**行列**（matrix）。`M` は2行3列の行列
- さらに何枚も重ねたもの（3次元以上も含めた総称）：**テンソル**（tensor）

| 次元数（ランク） | 呼び名 | 具体例 | `.shape` | 要素数 `.numel()` |
|---|---|---|---|---|
| 0次元 | スカラー（数1個） | `torch.tensor(6)` | `[]` | $1$ |
| 1次元 | ベクトル | `torch.tensor([1, 2, 3])` | `[3]` | $3$ |
| 2次元 | 行列（表） | `M`（2行3列） | `[2, 3]` | $2 \times 3 = 6$ |
| 3次元 | 3次元テンソル | 第3章の `out.logits` | `[1, 6, 151936]` | $1 \times 6 \times 151936$ |

**多次元インデックスの読み方**（すべて **0始まり**、`[行, 列]` の順）：
- `M[0]` → 0行目ぜんぶ：`[1, 2, 3]`（形 `[3]`）
- `M[:, 1]` → 全行の1列目：`[2, 5]`（形 `[2]`。`:` は「その軸を全部」の意味）
- `M[1, 2]` → 1行目の2列目：`6`（形 `[]`）

テンソルを扱うときに一番大事なのは **形**（shape）です。この先、エラーの半分以上は「形が合わない」ことが原因です。迷ったら、とにかく `.shape` を `print` しましょう。これはこの教科書で一番役に立つアドバイスかもしれません。
:::

:::fe 2次元配列
基本情報の擬似言語やアルゴリズムの問題で出てくる「2次元配列」が、まさに行列です。`M[1, 2]` は「1行目の2列目」。ただしPythonは0から数えるので、人間の感覚では「2行目の3列目」です。試験の問題が1から数えるか0から数えるかは、毎回確認しましょう。
:::

:::exercise ch06-q02 ch06-q03
:::

## bigramの表を作る

いよいよ本題です。第4章の「今の文字（行）×次の文字（列）」の表を、2061×2061の行列として作ります。

```python
n = int(len(text) * 0.9)
train_text, val_text = text[:n], text[n:]

pairs = Counter(zip(train_text, train_text[1:]))
N = torch.zeros((V, V))
for (a, b), count in pairs.items():
    N[stoi[a], stoi[b]] = count

print(N.shape)
print("「先」→「生」の回数：", N[stoi["先"], stoi["生"]].item())
print("表のマスの数：", N.numel(), " うち0でないマス：", (N > 0).sum().item())
```

```output
torch.Size([2061, 2061])
「先」→「生」の回数： 597.0
表のマスの数： 4247721  うち0でないマス： 20395
```

:::python .item() と比較
`N[i, j]` の結果は「数が1つだけ入ったテンソル」です。`.item()` を付けると、ふつうのPythonの数として取り出せます。<br>
`N > 0` は、全部のマスについて「0より大きい？」を調べた、True/Falseの表を作ります。それを `.sum()` すると、Trueの数（＝0でないマスの数）が数えられます。
:::

約420万マスのうち、0でないのは約2万マス（0.5%以下）。第4章で話した「スパース（まばら）」が、数字で見えました。

:::scaffold 理解のための最小コード：`.shape`・`.dtype`・`.item()`・`.numel()`
| 属性 / メソッド | 具体例と出力 | 型 | 役割 |
|---|---|---|---|
| `x.shape` | `torch.Size([2, 3])` | `torch.Size` | 各軸の長さ（形）。デバッグの最優先チェック項目 |
| `x.dtype` | `torch.float32` / `torch.int64` / `torch.bool` | `torch.dtype` | 中身の数値型（`torch.zeros` は既定で `float32`、整数リストは `int64`） |
| `x.numel()` | `6`（$2 \times 3$） | `int` | テンソル内の総要素数（number of elements） |
| `s.item()` | `tensor(597.0).item()` → `597.0` | `float` / `int` | **要素1個だけ**のテンソルから普通のPython数値を取り出す |

```python no-run
import torch
t_int = torch.tensor([1, 2, 3])          # dtype: torch.int64（ID・インデックス用）
t_flt = torch.tensor([1.0, 2.0, 3.0])    # dtype: torch.float32（確率・重み用）
mask = (t_int > 1)                       # tensor([False, True, True]), dtype: torch.bool
print(mask.sum(), mask.sum().item())     # tensor(2) 2
```

また、テンソルの総要素数を保ったまま形を変える操作に **`.view(...)`** と **`.reshape(...)`** があります（第9章以降で多用します）。

```python no-run
x = torch.arange(6).reshape(2, 3)        # 形 [6] → [2, 3]
xt = x.transpose(0, 1)                   # 軸を入れ替えて [3, 2]（メモリ上は不連続になる）
# xt.view(6)                             # RuntimeError! メモリが不連続だと .view() は失敗する
print(xt.reshape(6))                     # OK! 必要なら自動でコピーして [6] に変形
print(xt.contiguous().view(6))           # OK! 連続化してから .view() しても同じ
```

- **`.view(...)`**：メモリをコピーせず高速に形だけ変えるが、メモリが連続（contiguous）でないとエラーになる。
- **`.reshape(...)`**：連続なら `.view()` と同じ（コピーなし）、不連続なら自動でコピーして安全に変形してくれる。迷ったら `.reshape()` を使うと事故を防げます（[付録B](b-python.html)にも整理あり）。
:::

:::exercise ch06-q04
:::

## 回数を確率に変える：行ごとの合計とブロードキャスト

回数を確率にするには、各行を「その行の合計」で割ればよいのでした。スムージングの `k` も足しておきます。

```python
k = 0.01
row_sums = (N + k).sum(dim=1, keepdim=True)
print(row_sums.shape)

P = (N + k) / row_sums
print(P.shape)
print("各行の合計（最初の5行）：", P.sum(dim=1)[:5])
```

```output
torch.Size([2061, 1])
torch.Size([2061, 2061])
各行の合計（最初の5行）： tensor([1.0000, 1.0000, 1.0000, 1.0000, 1.0000])
```

:::theory 合計の方向と、ブロードキャスト
`sum(dim=1)` は「1番目の軸（横方向）に沿って足す」、つまり**各行の合計**です。`dim=0` なら各列の合計になります。`keepdim=True` は「足した軸を消さずに長さ1で残す」指定で、結果の形は `[2061, 1]`（縦に2061個並んだ数）になります。

- `dim=0`：縦方向に足す（0番目の軸をつぶす → 各**列**の合計になる）
- `dim=1`：横方向に足す（1番目の軸をつぶす → 各**行**の合計になる）

2行3列の具体例 $M = \begin{pmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{pmatrix}$（形 `[2, 3]`）で手計算してみましょう：
- `M.sum(dim=0)` → 縦に足す：`[1+4, 2+5, 3+6] = [5, 7, 9]`（形 `[3]`）
- `M.sum(dim=1)` → 横に足す：`[1+2+3, 4+5+6] = [6, 15]`（形 `[2]`）
- `M.sum(dim=1, keepdim=True)` → 横に足し、軸1を長さ1で残す：`[[6], [15]]`（形 `[2, 1]`）

そして `(N + k) / row_sums` では、形が `[2061, 2061]` と `[2061, 1]` で違うのに、割り算ができています。これは **ブロードキャスト** という仕組みで、長さ1の軸が自動的に「横にコピーされた」ものとして扱われるからです。

<div class="math-display">[[a, b, c],      [[x],        [[a/x, b/x, c/x],
 [d, e, f]]  ÷   [y]]    →    [d/y, e/y, f/y]]</div>

各行が、その行の合計で割られます。for文なしで、420万マスの割り算が一瞬です。
:::

:::scaffold ステップで理解するブロードキャストの「右揃えルール」
2つのテンソルの形が違うとき、PyTorchは次の2ステップで計算できるか判定します。
1. **2つの形を右端にそろえて並べる**（足りない左側には `1` を補って考える）
2. **各軸について「数字が一致する」または「どちらかが `1`」ならOK**（`1` の側がもう片方の長さにコピーされる）

| 左の形 | 右の形 | 右揃えにした姿 | 判定と結果の形 |
|---|---|---|---|
| `[2, 3]` | `[2, 1]` | `(2, 3)` と `(2, 1)` | **OK** → `[2, 3]`（右の軸1が横に3倍コピー） |
| `[2, 3]` | `[3]` | `(2, 3)` と `(1, 3)` | **OK** → `[2, 3]`（右の軸0が縦に2倍コピー） |
| `[2, 3]` | `[2]` | `(2, 3)` と `(1, 2)` | **ERROR**（右端が `3` と `2` で不一致、かつどちらも `1` でない） |
| `[2, 1]` | `[1, 3]` | `(2, 1)` と `(1, 3)` | **OK** → `[2, 3]`（お互いに引き伸ばされる） |
:::

:::warn keepdim を忘れると「静かなバグ」が起きる！（2×2の具体例で実証）
`keepdim=True` を付けないと、`row_sums` の形は `[2061]`（1次元）になります。右揃えルールのため、正方形 `[2061, 2061]` とは次のように見なされます。

<div class="math-display">[2061, 2061] と [2061] → [2061, 2061] と [1, 2061] として扱われる</div>

小さな 2×2 行列 $N = \begin{pmatrix} 1 & 3 \\ 6 & 2 \end{pmatrix}$（各行の合計は 4 と 8）で、**正しい計算**と **`keepdim` 忘れのバグ** を手計算で比べてみましょう：

- **正しい計算（`keepdim=True`、形 `[2, 1]`＝`[[4], [8]]`）**：横にコピーされて `[[4, 4], [8, 8]]` で割る
  $$P = \begin{pmatrix} 1/4 & 3/4 \\ 6/8 & 2/8 \end{pmatrix} = \begin{pmatrix} 0.25 & 0.75 \\ 0.75 & 0.25 \end{pmatrix} \quad \text{（各行の合計：1.0, 1.0）}$$
- **バグ（`keepdim` 忘れ、形 `[2]` → `[1, 2]`＝`[[4, 8]]`）**：縦にコピーされて `[[4, 8], [4, 8]]` で**列ごと**に割ってしまう！
  $$\text{bad\_P} = \begin{pmatrix} 1/4 & 3/8 \\ 6/4 & 2/8 \end{pmatrix} = \begin{pmatrix} 0.25 & 0.375 \\ \mathbf{1.5} & 0.25 \end{pmatrix} \quad \text{（確率が1.5！各行の合計も 0.625, 1.75！）}$$

```python no-run
import torch
N_small = torch.tensor([[1., 3.], [6., 2.]])
print("正しい P:\n", N_small / N_small.sum(dim=1, keepdim=True))
print("バグ bad_P:\n", N_small / N_small.sum(dim=1))   # エラーにならず 1.5 が出る！
```

正方形行列では右端がたまたま一致するため、**エラーにならずに間違った答えが出ます**。形を `print` して `P.sum(dim=1)` が1になるか確かめるクセをつけましょう。
:::

:::exercise ch06-q05 ch06-q06 ch06-q07 ch06-q08 ch06-q09
:::

## 損失を一瞬で計算する

第5章では、for文で1文字ずつ損失を計算しました。テンソルなら、こうなります。

```python
val_ids = torch.tensor([stoi[c] for c in val_text])
xs, ys = val_ids[:-1], val_ids[1:]

start = time.time()
probs = P[xs, ys]
loss = -probs.log().mean()
print(f"検証データの損失：{loss.item():.3f}（{time.time() - start:.4f}秒）")
```

```output-example
検証データの損失：3.581（0.0012秒）
```

第5章と同じ **3.581** です。`P[xs, ys]` は「`xs` の各文字の行の、`ys` の各文字の列」をいっぺんに取り出す書き方（**高度なインデックス**）で、16,246個の確率が一度に手に入ります。`.log()` で全部の対数をとり、`.mean()` で平均。3行で損失が出ました。

:::scaffold 3×3で比べる：`P[xs, ys]` と `P[idx][:, idx]` の決定的な違い
すぐ下のヒートマップでは `sub = P[idx][:, idx]` という似た書き方が出てきます。小さな3×3行列で、返る**形**の違いを見ておきましょう。

`P = [[10, 11, 12], [20, 21, 22], [30, 31, 32]]` として、`xs = [0, 2]`, `ys = [1, 0]`、`idx = [0, 2]` のとき：

| 書き方 | 取り出し方 | 結果（形） |
|---|---|---|
| `P[xs, ys]` | 組ごとに1マスだけ：`P[0, 1]` と `P[2, 0]` | **`[11, 30]`**（形 `[2]`、1次元） |
| `P[idx][:, idx]` | まず `0` 行と `2` 行を選び、次にその `0` 列と `2` 列を選ぶ | **`[[10, 12], [30, 32]]`**（形 `[2, 2]`、小表） |
:::

:::sensei
同じことをfor文でやると、パソコンにもよるが100倍くらい時間がかかる。テンソルの計算は、中身がC言語などで書かれた高速なプログラムで、しかもまとめて処理されるからだ。「Pythonでfor文を書いたら負け」という格言が、機械学習の世界にはある。……まあ、第4章で散々書いたけどね。
:::

:::exercise ch06-q10
:::

## 表を眺める

表の一部を、色の濃さで描いてみましょう。

```python
!pip install -q matplotlib-fontja
```

```python
import matplotlib.pyplot as plt
import matplotlib_fontja

look = ["私", "先", "生", "は", "の", "に", "を", "た", "。", "、", "奥", "さ", "ん", "Ｋ"]
idx = [stoi[c] for c in look]
sub = P[idx][:, idx]

plt.figure(figsize=(6, 5))
plt.imshow(sub, cmap="Blues")
plt.xticks(range(len(look)), look)
plt.yticks(range(len(look)), look)
plt.xlabel("次の文字")
plt.ylabel("今の文字")
plt.colorbar(label="確率")
plt.title("bigramの確率表（一部）")
plt.show()
```

![bigramの確率表の一部。先→生、奥→さ、さ→ん、私→は、。→私などが濃い](img/figs/06-tensors/cell7_0.png)

「先→生」「奥→さ」「さ→ん」（奥さん！）が濃く光っています。この表こそが、bigramモデルの「頭の中」のすべてです。

## 表から文章を作る

テンソル版の生成も作っておきましょう。`torch.multinomial` は、第3章で自作したくじ引きのテンソル版です。

```python
g = torch.Generator().manual_seed(0)
ix = stoi["私"]
out = ["私"]
for _ in range(60):
    ix = torch.multinomial(P[ix], num_samples=1, generator=g).item()
    out.append(itos[ix])
print("".join(out))
```

```output
私は段加減です。そう渇様子先生といと私はた。しまで。私は一種を極ったがら見える資刹郵濯耐皇奪焼肩煎諺者櫓剛示樹息貪橋の男で
```

（出てくる文章は、乱数の種 `manual_seed(0)` の数字を変えると変わります。）

:::minato
途中で「資刹郵濯耐皇奪…」って、読めない漢字が延々と続いてますけど……。
:::

:::sensei
いいところに気づいた！ これは**スムージングの副作用**だ。珍しい文字の行は、数えた回数の合計がとても少ない。そこに全部の文字へ0.01ずつ、合計 $0.01 \times 2061 \approx 20.6$ 回分の「おまけ」を足すと、おまけのほうが本物の回数より多くなってしまう。するとその行は、ほとんど「でたらめ」になる。一度珍しい文字に迷い込むと、次も珍しい文字、その次も……と抜け出せなくなるんだ。数えるだけのモデルの、もう1つの限界だね。
:::

:::exercise ch06-q11
:::

## one-hotと行列の掛け算

最後に、次の章から何度も出てくる大事な計算を1つ。**行列の掛け算**です。

文字「私」を、「私」の位置だけ1で、残りが全部0の長さ2061のベクトルで表すことにします。これを **one-hot**（ワンホット、1か所だけ熱い）ベクトルと言います。

```python
import torch.nn.functional as F

x = F.one_hot(torch.tensor(stoi["私"]), num_classes=V).float()
print(x.shape, x.sum())

row = x @ P            # one-hot × 確率表
print(row.shape)
print(torch.allclose(row, P[stoi["私"]]))
```

```output
torch.Size([2061]) tensor(1.)
torch.Size([2061])
True
```

`@` は行列の掛け算の記号です。one-hotベクトルに表を掛けると、**表の「私」の行がそのまま取り出される**ことが確かめられました（`allclose` は「ほぼ等しい？」を調べる関数）。

:::python `.float()`・`torch.Generator`・`torch.randn`・1次元内積
- **`.float()` が必要な理由**：`F.one_hot(...)` は整数（`int64`）を返しますが、行列積 `@` は確率表 `P`（`float32`）と**型（`dtype`）を揃える**必要があります。
- **1次元どうしの `@`（内積）**：ベクトル `a` `[3]` と `b` `[3]` の `a @ b` は「同じ位置どうしを掛けて足したスカラー1個」（例：`1*10+2*20+3*30 = 140`）を返します。
- **`torch.Generator().manual_seed(0)`**：同じ乱数を毎回再現するための「専用のサイコロ」です（`random.seed(0)` の PyTorch 版）。また、少し下で出てくる **`torch.randn(2000, 2000)`** は、平均0・標準偏差1の正規分布 $\mathcal{N}(0, 1)$ からランダムな小数を並べた行列を作ります。
- **演習でよく使うPython小技**：`any(条件 for ...)` は「1つでも当てはまれば `True`」、`raise ValueError("理由")` は「不正な入力が来たときに分かりやすいエラーを出して止める」書き方です。
:::

:::math 行列の掛け算 `@`：9ステップで理由から理解する
**① 解決したい問題**：「入力の重み付き和」や「表からの行の取り出し」を、1件ずつではなく何千件分も一気に・微分（第7章）可能な数式で計算したい。

**② 要素ごとの積 `*` と行列積 `@` の決定的な違い**：
- `A * B`：同じ位置のマスどうしを掛けるだけ（形が一致するかブロードキャストが必要）。
- `A @ B`：左の**行**と右の**列**の同じ位置どうしを掛けて足す（**内積**を全ペアで計算する）。

**③ 小さな例で手計算（`1×2 @ 2×3` と `2×2 @ 2×2`）**：
まず `1×2` と `2×3` の積です。

$$\begin{pmatrix} 1 & 2 \end{pmatrix} \begin{pmatrix} 3 & 4 & 5 \\ 6 & 7 & 8 \end{pmatrix} = \begin{pmatrix} 1\cdot3+2\cdot6 & 1\cdot4+2\cdot7 & 1\cdot5+2\cdot8 \end{pmatrix} = \begin{pmatrix} 15 & 18 & 21 \end{pmatrix}$$

2行2列どうしでも同じ手順です（左の `i` 行目 × 右の `j` 列目 ＝ 結果の `(i, j)` マス）：
$$\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix} \begin{pmatrix} 5 & 6 \\ 7 & 8 \end{pmatrix} = \begin{pmatrix} 1\cdot5+2\cdot7 & 1\cdot6+2\cdot8 \\ 3\cdot5+4\cdot7 & 3\cdot6+4\cdot8 \end{pmatrix} = \begin{pmatrix} 19 & 22 \\ 43 & 50 \end{pmatrix}$$

左の**行**と右の**列**の、同じ位置どうしを掛けて足す。これをすべての組み合わせでやります。

```python
A = torch.tensor([[1., 2.]])
B = torch.tensor([[3., 4., 5.],
                  [6., 7., 8.]])
print(A @ B)
print(A.shape, "@", B.shape, "→", (A @ B).shape)
```

```output
tensor([[15., 18., 21.]])
torch.Size([1, 2]) @ torch.Size([2, 3]) → torch.Size([1, 3])
```

**④ 一般式と形のルール**：
$$(AB)_{i, j} = \sum_{t=0}^{k-1} A_{i, t}\, B_{t, j}$$
- **形のルール**：$(n \times k)$ の行列と $(k \times m)$ の行列を掛けると、$(n \times m)$ になります。**真ん中の $k$ が一致していないと掛けられません**（例：`[2, 3] @ [2, 3]` はエラー、`[32, 2061] @ [2061, 64]` は `[32, 64]`）。これが「形が合わない」エラーの正体です。

**⑤ なぜ `one-hot × 行列 ＝ 行の取り出し` になるのか？（具体計算）**：
$$\begin{pmatrix} 0 & 1 & 0 \end{pmatrix} \begin{pmatrix} 10 & 20 \\ 30 & 40 \\ 50 & 60 \end{pmatrix} = 0\cdot\begin{pmatrix} 10 & 20 \end{pmatrix} + 1\cdot\begin{pmatrix} 30 & 40 \end{pmatrix} + 0\cdot\begin{pmatrix} 50 & 60 \end{pmatrix} = \begin{pmatrix} 30 & 40 \end{pmatrix}$$
one-hotベクトルを掛けると、「1の位置の行 × 1」以外は全部「× 0」で消えるので、1の位置の行がそのまま出てくるのです。

**⑥ 純粋なPythonの3重ループとの対応**：
```python no-run
# (n x k) @ (k x m) -> (n x m) の正体は、実はこの3重ループ！
C = []
for i in range(n):            # 左の行列の「行」を選ぶ
    row = []
    for j in range(m):        # 右の行列の「列」を選ぶ
        total = 0.0
        for t in range(k):    # 同じ位置どうしを掛けて足す（内積）
            total += A[i][t] * B[t][j]
        row.append(total)
    C.append(row)
# 慣れてきたら、同じ計算を1行で書くこともあります：
# C = [[sum(A[i][t] * B[t][j] for t in range(k)) for j in range(m)] for i in range(n)]
```
:::

:::theory なぜこれが大事なのか
「one-hot × 表 ＝ 表の行を取り出す」。当たり前に見えますが、ここに大事な発想の転換があります。

- 今は、表の中身（確率）を**数えて**決めました
- でも、表の中身を**学習で少しずつ調整する数（パラメータ）**にしたら？

第8章では、まさにそれをやります。表の中身を最初はでたらめにして、損失が小さくなるように少しずつ調整していくのです。そのためには「調整の方向」を知る必要があります。それが次の章の **微分** です。
:::

:::exercise ch06-q12 ch06-q13 ch06-q14 ch06-q15
:::

## GPUは何が速いのか

:::theory 並列計算
行列の掛け算は、「掛けて足す」をたくさん、**お互いに関係なく**計算できます。2061×2061の行列どうしの掛け算なら、約87億回の掛け算です。

- **CPU**：とても賢い職人が数人〜数十人。複雑な仕事が得意
- **GPU**：そこそこの作業員が数千人。単純な計算を**同時に**こなすのが得意

行列の掛け算は「単純な計算を大量に」の典型なので、GPUの独壇場です。LLMの計算のほとんどは行列の掛け算なので、LLMにはGPUが欠かせないのです。Colabで確かめたい人は、次を実行してみてください（CPUのままなら `cuda` の行は飛ばされます）。

```python
X = torch.randn(2000, 2000)
start = time.time(); _ = X @ X; print(f"CPU：{time.time() - start:.3f}秒")
if torch.cuda.is_available():
    Xg = X.to("cuda"); _ = Xg @ Xg; torch.cuda.synchronize()
    start = time.time(); _ = Xg @ Xg; torch.cuda.synchronize()
    print(f"GPU：{time.time() - start:.4f}秒")
```

```output-example
CPU：0.152秒
GPU：0.0021秒
```
:::

:::exercise ch06-q16
:::

:::paper 実数空間 $\mathbb{R}$・転置・アダマール積・論文の「縦ベクトル」流儀
論文の線形代数でつまずく最大の原因は、**「論文は縦ベクトル、PyTorch は横ベクトル（行バッチ）」**という流儀の違いです。ここで必ず整理しておきましょう。

| 論文の記号 | 読み方・意味 | PyTorch / 形の対応 |
|---|---|---|
| $x \in \mathbb{R}^d$ | 長さ $d$ の実数ベクトル（ふつう**縦** $d \times 1$） | `shape == [d]` |
| $W \in \mathbb{R}^{n \times m}$ | $n$ 行 $m$ 列の実数行列 | `shape == [n, m]` |
| $X \in \mathbb{R}^{B \times T \times d}$ | 3次元テンソル（バッチ×長さ×次元） | `shape == [B, T, d]` |
| $A^\top$（または $A^T$） | **転置**（行と列を入れ替える） | `A.T` または `A.transpose(-2, -1)` |
| $A \odot B$ | **アダマール積**（同じ位置の要素ごとの積） | `A * B`（行列積 `@` とは別物！） |
| $u \cdot v = u^\top v$ | 1次元ベクトル同士の**内積**（掛けて足して1個の数） | `(u * v).sum()` または `u @ v` |

**最重要：論文の $Wx + b$ と PyTorch の `x @ W.T + b` の対応表**

| 項目 | 数学・論文の慣習（縦ベクトル） | PyTorch の慣習（行バッチ） |
|---|---|---|
| 入力 $x$ | 1件＝縦ベクトル $\mathbb{R}^{d_{\text{in}} \times 1}$ | $B$ 件＝横並び $\mathbb{R}^{B \times d_{\text{in}}}$ |
| 重み $W$ | $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ | `nn.Linear` の `weight` も同じ **`[out, in]`**！ |
| 計算式 | $y = Wx + b$（形 $[d_{\text{out}}, 1]$） | `y = x @ W.T + b`（形 `[B, out]`） |

つまり、$W$ の中身の形は同じですが、$x$ が左に並んでいるので転置 $W^\top$ を掛けています（$(Wx)^\top = x^\top W^\top$）。第9章の `nn.Linear` でまさにこの形が登場します！
:::

:::deep NumPyとの関係
Pythonで数の表を扱う道具としては、**NumPy**（ナムパイ）も有名です。`numpy.array` はテンソルとほぼ同じ使い心地で、データ分析ではNumPyが主役です。PyTorchのテンソルはNumPyの配列に「GPUで動く」「微分を自動で計算できる（次の章）」機能を足したもの、と考えてOKです。`t.numpy()` と `torch.from_numpy(a)` で行き来できます。
:::

:::checklist
- テンソルの足し算・掛け算がfor文なしでできることを確かめた
- `.shape` で形を確認するクセがついた
- bigramの表を行列 `N` として作り、確率の表 `P` に変換した
- テンソルで損失を計算し、第5章と同じ3.581になった
- one-hot × 行列 ＝ 行の取り出し、を確かめた
:::

:::recap
- **テンソル**は数を並べた箱。1次元がベクトル、2次元が行列。一番大事なのは **形（shape）**
- テンソルの計算はfor文なしで全要素をまとめて処理するので、とても速い
- `sum(dim=1, keepdim=True)` と **ブロードキャスト** で、各行を合計で割れる
- 行列の掛け算の形のルール：$(n \times k) @ (k \times m) = (n \times m)$
- **one-hot × 表 ＝ 表の行の取り出し**。この表の中身を「学習で決める」のが次の目標
:::

:::sensei
表の中身を「数える」のではなく「学習で決める」。そのためには、中身を少し変えたら損失がどう変わるかを知る必要がある。それを教えてくれるのが**微分**だ。次の章は、坂道を転がるボールの話から始めよう。物理屋の血が騒ぐね。
:::
