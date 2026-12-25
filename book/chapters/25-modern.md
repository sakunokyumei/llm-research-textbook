{"title": "最新LLMの部品を移植する", "short": "最新の部品を移植", "subtitle": "RoPE・RMSNorm・SwiGLU・MoEを自分のGPTに入れて、公平に比べる", "time": "2〜3時間", "env": "cpu", "level": 5, "builds": "第12章のGPTを、LlamaやQwenと同じ部品（RMSNorm・SwiGLU・RoPE）に置き換えた「現代版ミニGPT」と、その効果を確かめる比較実験。MoE層の試作も", "theory": ["RMSNorm（LayerNormの簡略版）", "SwiGLU（門番つきのフィードフォワード）", "RoPE（回転位置埋め込み）と相対位置", "公平な比較実験の作り方（同じ条件・複数のシード）", "MoE（専門家の混合）とルーティング", "長いコンテキスト・推論モデル・状態空間モデル・マルチモーダル・解釈可能性の地図"], "python": ["`torch.rsqrt`", "`F.silu`", "三角関数 `torch.cos` / `torch.sin`", "`F.scaled_dot_product_attention`（第16章）"]}

:::goal
第12章のGPTは、2019年のGPT-2とほぼ同じ設計でした。その後のLLM（Llama、Qwen、Gemmaなど）は、いくつかの部品を改良しています。この章では、その代表的な部品を**自分のGPTに移植**し、本当に良くなるのかを**公平な実験**で確かめます。論文を読んで「良いらしい」で終わらせず、自分の手で確かめる。それが研究の第一歩です。
:::

:::review-bridge 第10章・第11章・第12章とのつながり
この章で移植する4つの最新部品は、どれも第2〜3部で自分の手で書いた部品の「進化版」です！

- **第10章（LayerNorm）** → 平均引きを省いて速くシンプルにした **RMSNorm** へ
- **第11章（Attention と足し算式の位置埋め込み `pos_emb`）** → QueryとKeyのベクトルを2D回転させて相対位置 $m - n$ を自然に伝える **RoPE** へ
- **第12章（FeedForward と Transformer Block）** → 門番つきの **SwiGLU**、さらに専門家を使い分ける **MoE** へ
:::

:::minato
最新のモデルの部品って、難しそうです……。
:::

:::sensei
1つ1つは、驚くほど短いコードだよ。RMSNormは5行、SwiGLUは3行、RoPEも10行ほど。大事なのは部品の難しさじゃなくて、「本当に良くなったのか？」を確かめる**実験の作法**のほうだ。今日はキミが研究者だ。
:::

## 準備と、比べる相手（ベースライン）

:::tip 実行環境とリソースの目安
- **環境**：CPUで完走できます（GPU不要）。
- **ダウンロードとメモリ**：初回に `minigpt.py`（約4KB）と青空文庫『こころ』（約350KB）を取得します。必要RAMは約1GBです。
- **所要時間**：1500ステップの学習1回あたりCPUで2〜5分（ベースライン2シード＋現代版2シードの計4回で合計10〜20分、GPUなら合計1分未満）。時間がないときは `steps=500`・`seed in [0]` で動作確認してから本実験へ進めます。推奨ライブラリは `requirements-book.txt` を参照してください。
:::

第12章と同じ小さな設定（2層・幅64・窓64・1500ステップ）を使います。CPUでも1回数分で終わるので、何度も実験できます。

```python
!wget -nv https://raw.githubusercontent.com/sakunokyumei/llm-research-textbook/main/code/minigpt.py
import os, re, math, urllib.request
if not os.path.exists("minigpt.py"):
    raise RuntimeError("minigpt.py のダウンロードに失敗しました。ネットワーク接続を確認して再実行するか、付録E（エラー辞典）を参照してください。")
import torch
import torch.nn as nn
import torch.nn.functional as F
from minigpt import GPT

def load_soseki(file_id="773_ruby_5968"):
    url = ("https://raw.githubusercontent.com/aozorahack/aozorabunko_text/"
           "0984f7dc18a2270bdfd2ff99bf14fd1b3ebb4f65/"
           f"cards/000148/files/{file_id}/{file_id}.txt")
    try:
        text = urllib.request.urlopen(url, timeout=30).read().decode("cp932")
    except Exception as e:
        raise RuntimeError(
            f"青空文庫の取得に失敗しました（{e}）。ネットワーク接続を確認して再実行するか、付録E（エラー辞典）を参照してください。"
        ) from e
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
data = torch.tensor([stoi[c] for c in text])
n = int(len(data) * 0.9)
train_data, val_data = data[:n], data[n:]
T = 64

def get_batch(data, g):
    ix = torch.randint(0, len(data) - T, (32,), generator=g)
    return torch.stack([data[i:i + T] for i in ix]), torch.stack([data[i + 1:i + T + 1] for i in ix])

@torch.no_grad()
def val_loss(model):
    model.eval()
    starts = range(0, len(val_data) - T - 1, T)
    xs = torch.stack([val_data[i:i + T] for i in starts])
    ys = torch.stack([val_data[i + 1:i + T + 1] for i in starts])
    loss = model(xs, ys)[1].item()
    model.train()
    return loss

def experiment(make_model, seed, steps=1500):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = make_model()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(steps):
        x, y = get_batch(train_data, g)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return val_loss(model), sum(p.numel() for p in model.parameters())

base = lambda: GPT(V, block_size=T, n_embd=64, n_head=4, n_layer=2, dropout=0.0)   # 現代版に合わせてドロップアウトなし
results = {"ベースライン（GPT-2型）": [experiment(base, seed) for seed in [0, 1]]}
for name, rs in results.items():
    print(name, "検証損失：", [round(r[0], 3) for r in rs], " パラメータ：", rs[0][1])
```

```output
ベースライン（GPT-2型） 検証損失： [3.21, 3.275]  パラメータ： 369677
```

:::theory 公平な比較の作法
「新しい部品で良くなった」と言うためには、**部品以外のすべてを同じにする**必要があります。

- 同じデータ、同じ分け方（訓練・検証）
- 同じステップ数、同じバッチの大きさ、同じ学習率、同じ正則化（ドロップアウトの有無など）
- **パラメータの数をなるべくそろえる**（大きくすれば良くなるのは当たり前なので）
- **シード（乱数の種）を変えて何回か**やる。1回だけだと、たまたまかもしれない（第20章）

ここでは、シード0と1の2回ずつ実験します。本当は5回以上やりたいところですが、時間との相談です。研究の世界では、この「何回やって、どれくらいばらついたか」を必ず書きます。
:::

:::exercise ch25-q01
:::

## 部品1：RMSNorm

```python
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
print(RMSNorm(4)(x))
```

```output
tensor([[0.3651, 0.7303, 1.0954, 1.4606]], grad_fn=<MulBackward0>)
```

:::math RMSNorm：9ステップで LayerNorm との違いを理解する
**① 解決したい具体的な問題**：深いTransformerでベクトルの大きさが暴走しないよう正規化したいが、毎層で何度も走る正規化をもっと軽く速くしたい。

**② LayerNorm のどこが重かったのか？**：第10章のLayerNormは「①平均 $\mu$ を求めて全要素から引く（中心化）→ ②分散を求めて標準偏差で割る（スケーリング）→ ③重み $w$ を掛けてバイアス $b$ を足す」という2段階の集計が必要でした。

**③ 新しい発想**：「大事なのはベクトルの**大きさ（スケール）を揃えること**であり、平均を0にずらす処理とバイアスは省いても性能はほぼ変わらないのでは？」→ **平均引きを丸ごと省略した RMSNorm**（Root Mean Square Normalization）！

**④ 記号の1つ1つの読み方**：
$$\mathrm{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}} \cdot w$$
- $d$：ベクトルの次元数（`dim`）
- $\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2}$：**RMS（2乗平均平方根）**。各要素を2乗 → 平均 → 平方根
- $\epsilon$：全要素0のときのゼロ除算を防ぐ極小値（例：`1e-6`）
- $w$：次元ごとの学習可能な倍率（初期値はすべて `1.0`）

**⑤ 小さな数字で手計算（LayerNorm との比較）**：$x = [1, 2, 3, 4]$、$w = [1, 1, 1, 1]$ のとき：
- 2乗：$[1^2, 2^2, 3^2, 4^2] = [1, 4, 9, 16]$
- 2乗の平均：$(1 + 4 + 9 + 16) / 4 = 30 / 4 = 7.5$
- RMS：$\sqrt{7.5} \approx 2.7386$
- 割り算：$[1/2.739,\ 2/2.739,\ 3/2.739,\ 4/2.739] \approx [0.365,\ 0.730,\ 1.095,\ 1.461]$（上のPyTorch出力と完全一致！）
- **LayerNorm との違い**：LayerNormなら先に平均 `2.5` を引くため `[-1.34, -0.45, +0.45, +1.34]`（平均0）になりますが、RMSNormは平均を引かないため全要素プラスのまま「2乗平均が1」に揃います！

**⑥ 純粋Pythonでの実装イメージ**：
```python no-run
import math
xs = [1.0, 2.0, 3.0, 4.0]
rms = math.sqrt(sum(v * v for v in xs) / len(xs) + 1e-6)
print([round(v / rms, 4) for v in xs])   # [0.3651, 0.7303, 1.0954, 1.4606]
```

**⑦ なぜ `torch.rsqrt` を使うのか**：`rsqrt(v)` は平方根の逆数 $1 / \sqrt{v}$ です。GPUでは割り算より逆数平方根の掛け算のほうが高速だからです。

**⑧ 検算の性質**：$w = 1$ のとき、RMSNormの出力 $y$ の2乗平均 $\frac{1}{d}\sum y_i^2$ は必ず $1.0$ になります。

**⑨ 現代LLMでの採用**：Llama・Qwen・Gemmaなど、近年の主要オープンLLMのほぼすべてがLayerNormの代わりにRMSNormを採用しています。
:::

:::exercise ch25-q02 ch25-q03 ch25-q04
:::

## 部品2：SwiGLU

```python
class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)   # 門番（SiLUを通す。Qwenの gate_proj）
        self.w3 = nn.Linear(dim, hidden, bias=False)   # 中身（Qwenの up_proj）
        self.w2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))
```

:::math SwiGLU：9ステップで「門番（ゲート）」の計算と $\frac{8}{3}d$ ルールを理解する
**① 解決したい具体的な問題**：第12章のフィードフォワード層（FFN）`w2(GELU(w1(x)))` の表現力を、パラメータ数を増やさずに引き上げたい。

**② 従来のFFNの限界**：1本の全結合層で広げて活性化関数を通すだけでは、「どの特徴量を通し、どの特徴量を閉じるか」を別の経路で動的に制御できませんでした。

**③ 新しい発想**：広げる全結合層を**2本（中身 `w3` と門番 `w1`）**に分け、門番の出力を **SiLU**（$\mathrm{SiLU}(z) = z \cdot \sigma(z)$、GELUに似た滑らかな関数）に通してから、中身と**要素ごとに掛け算（$\odot$）**する！

**④ 数式とQwen/Llamaの層名の対応**：
$$\mathrm{SwiGLU}(x) = W_2\Big(\mathrm{SiLU}(W_1 x) \odot (W_3 x)\Big)$$
- $W_1$（`gate_proj`）：門番を作る線形層
- $W_3$（`up_proj`）：情報の中身を作る線形層
- $\odot$：同じ位置どうしの**要素ごとの掛け算**（内積ではない！）
- $W_2$（`down_proj`）：元の次元 `dim` に戻す線形層

**⑤ 小さな数字でゲートの動きを手計算**：
あるトークンで、門番 $\mathrm{SiLU}(W_1 x) = [0.05,\ 2.00]$、中身 $W_3 x = [10.0,\ 3.0]$ だったとします。
$$\mathrm{SiLU}(W_1 x) \odot (W_3 x) = [0.05 \times 10.0,\ 2.00 \times 3.0] = [0.5,\ 6.0]$$
チャネル0は中身が `10.0` と大きくても門番がほぼ閉じて `0.5` に抑えられ、チャネル1は門番が開いて `6.0` へ増幅されました！

**⑥ なぜ隠れ幅を $4d$ ではなく $\frac{8}{3}d$（≒2.67倍）にするのか？**
- 従来FFN（行列2つ、幅 $4d$）：パラメータ数 $= 2 \times d \times (4d) = 8d^2$
- SwiGLU（行列3つ、幅 $h$）：パラメータ数 $= 3 \times d \times h$
- これを等しくすると $3dh = 8d^2 \implies h = \dfrac{8}{3}d$！ 例：$d = 60$ なら $h = 160$（従来は $240$）でパラメータ数が完全一致します。

**⑦ Pythonでの最小イメージ**：
```python no-run
# 従来FFN：hidden = 4 * d（2行列：d->4d, 4d->d）
# SwiGLU：hidden = int(d * 8 / 3)（3行列：gate_proj, up_proj, down_proj）
```

**⑧ バイアスを省く理由**：現代LLMでは線形層の `bias=False` が定番で、RMSNormと合わせてシンプルかつ高速です。

**⑨ 第19章LoRAとのつながり**：第19章で `target_modules="all-linear"` を指定したとき、LoRAが付せんを貼った `gate_proj / up_proj / down_proj` の正体が、まさにこの3行の `SwiGLU` です！
:::

:::exercise ch25-q05 ch25-q06
:::

## 部品3：RoPE（回転位置埋め込み）

第11章で、Attentionは順番を知らないので、**位置の埋め込み**を足しました。でも、足す方式には弱点があります。「3番目と5番目」と「103番目と105番目」は、どちらも「2つ離れている」のに、モデルにとっては別の組み合わせに見えてしまうのです。言葉の関係で大事なのは、多くの場合「**何文字離れているか**（相対位置）」なのに。

**RoPE**（Rotary Position Embedding）は、位置を**足す**代わりに、QueryとKeyのベクトルを位置に応じた角度だけ**回転**させます。

```python
def rope_cache(T, hs, base=10000.0):
    freqs = 1.0 / (base ** (torch.arange(0, hs, 2).float() / hs))   # ペアごとの回転の速さ
    angles = torch.outer(torch.arange(T).float(), freqs)            # [T, hs/2]：位置 × 速さ
    return torch.cos(angles), torch.sin(angles)

def apply_rope(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]            # 数を2つずつペアにする
    T = x.shape[-2]
    c, s = cos[:T], sin[:T]
    out = torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)   # 各ペアを回転
    return out.flatten(-2)
```

:::python 1つ飛ばしのスライス、...、stack と flatten
小さな例で見ると分かりやすいです。`a = torch.arange(6)`（中身は `[0, 1, 2, 3, 4, 5]`）とすると、

- `a[0::2]` は「0番目から、2つ飛ばしで」→ `[0, 2, 4]`。`a[1::2]` は「1番目から、2つ飛ばしで」→ `[1, 3, 5]`。これで、隣どうしの数がペア（0と1、2と3、4と5）に分かれます
- `x[..., 0::2]` の `...` は「前の軸は全部そのまま」という意味です。`x` の形が `[T, hs]` でも `[B, T, hs]` でも、**最後の軸だけ**を1つ飛ばしで取り出せます
- `torch.stack([A, B], dim=-1)` は、AとBを最後の軸に並べて、ペアの形 `[…, 3, 2]` にします。`.flatten(-2)` は、最後の2つの軸をつないで1列に戻します。結果、`[A0, B0, A1, B1, A2, B2]` と、元の並び順に戻ります
- `torch.outer(a, b)` は、`a` と `b` の全部の組み合わせの掛け算の表（九九の表のようなもの）を作ります
- 下のセルの `q.expand(200, hs)` は、形 `[hs]` の `q` を、200行ぶん並べた `[200, hs]` に見せかけます（コピーはしません）。「200か所のどこにでも置ける」ようにするためです
:::

:::math RoPE（回転位置埋め込み）：9ステップで2D回転と相対位置 $m - n$ を完全に理解する
**① 解決したい具体的な問題**：Attentionが「文頭から何文字目か（絶対位置）」ではなく、「**2つの単語が何文字離れているか（相対位置 $m - n$）**」を自然に感じ取れるようにし、学習時より長い文章にも拡張しやすくしたい。

**② 足し算式の位置埋め込み（`pos_emb`）の弱点**：位置表を足す方式では、学習した最大長 `block_size` より先の位置番号が存在せず、また位置 $(5, 3)$ と $(105, 103)$ が同じ「2つ隣」であることが式の上で表現できません。

**③ 新しい発想**：ベクトルの要素を隣どうし2つずつ $(x_1, x_2)$ のペア（2次元平面の座標）に分け、位置 $m$ のQueryを角度 $m\theta$、位置 $n$ のKeyを角度 $n\theta$ だけ**2D回転**させる！

**④ 2次元回転行列の式と読み方**：
$$\begin{pmatrix} x_1' \\ x_2' \end{pmatrix} = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}\begin{pmatrix} x_1 \\ x_2 \end{pmatrix} = \begin{pmatrix} x_1\cos\theta - x_2\sin\theta \\ x_1\sin\theta + x_2\cos\theta \end{pmatrix}$$
- $\theta$：回転角度（ラジアン）。RoPEではペアごとに異なる回転速度（周波数 `freqs`：速く回る秒針〜ゆっくり回る時針）を掛けた $m\theta$ を使う
- $\cos\theta, \sin\theta$：原点中心・半径1の円周上の横（x）と縦（y）の座標

**⑤ 具体的な90°回転の手計算**：
点 $(1, 0)$（右向きの矢印）を反時計回りに **90°**（$\theta = \pi/2$、$\cos(\pi/2)=0, \sin(\pi/2)=1$）回してみましょう！
$$x_1' = 1 \cdot 0 - 0 \cdot 1 = 0, \qquad x_2' = 1 \cdot 1 + 0 \cdot 0 = 1 \implies (1, 0) \to (0, 1)$$
見事に真上の矢印 $(0, 1)$ になりました！もう90°回すと $(0, 1) \to (-1, 0)$。そして長さは常に $\sqrt{x_1'^2 + x_2'^2} = 1$ のまま変わりません。

**⑥ なぜ内積に相対距離 $m - n$ だけが自然に残るのか？**：
2本の時計の針 $q, k$ を思い浮かべてください。ベクトルの内積は「**2本の長さの積 × なす角の $\cos$**」で決まります。
- 位置 $m$ のQueryを $m\theta$ 回し、位置 $n$ のKeyを $n\theta$ 回すと、両方の長さが変わらず、**2本の間の開き角の変化はちょうど $(m - n)\theta$ だけ**になります！
- 数式でも、$(R_{m\theta} q)^\top (R_{n\theta} k) = q^\top R_{m\theta}^\top R_{n\theta} k = q^\top R_{-m\theta} R_{n\theta} k = q^\top R_{(n - m)\theta} k$（回転行列は「転置＝逆回転」すなわち $R_{m\theta}^\top = R_{-m\theta}$！）となり、絶対位置 $m, n$ は消えて**相対位置 $m - n$ だけ**が残ります。
- **`base=10000.0` の直感**：ペア番号が増えるほど回転速度が $1, 1/10, 1/100, \dots, 1/10000$ と遅くなります。速い針は「1〜2文字隣」、遅い針は「数千文字離れた文脈」の距離を測ります。また4次元テンソル `[B, n_head, T, hs]` では `cos[:T], sin[:T]`（形 `[T, hs/2]`）が自動で全バッチ・全ヘッドへブロードキャストされます。

**⑦ 純粋Pythonでの最小コード**：
```python no-run
import math
def rotate_2d(x, y, theta):
    c, s = math.cos(theta), math.sin(theta)
    return x * c - y * s, x * s + y * c
print(tuple(round(v, 3) for v in rotate_2d(1.0, 0.0, math.pi / 2)))   # (0.0, 1.0)
```

**⑧ 実装上の必須条件**：2要素ペアを作るため `head_size`（`dim // n_head`）は必ず**偶数**である必要があります。また回転するのは Query と Key だけで、Value には適用しません。

**⑨ 実際のPyTorchコードで相対位置不変性を検算しよう**：下のセルで $(5, 3)$ と $(105, 103)$ が小数第4位まで完全一致することを確かめます！
:::

```python
hs = 16
cos, sin = rope_cache(200, hs)
torch.manual_seed(0)
q, k = torch.randn(hs), torch.randn(hs)

def score_at(m, n):
    qm = apply_rope(q.expand(200, hs), cos, sin)[m]   # 位置mに置いたQuery
    kn = apply_rope(k.expand(200, hs), cos, sin)[n]   # 位置nに置いたKey
    return (qm @ kn).item()

print(f"位置(5, 3)の点数：{score_at(5, 3):.4f}")
print(f"位置(105, 103)の点数：{score_at(105, 103):.4f}")
print(f"位置(5, 1)の点数：{score_at(5, 1):.4f}")
```

```output
位置(5, 3)の点数：-1.8956
位置(105, 103)の点数：-1.8956
位置(5, 1)の点数：-3.3877
```

位置が(5, 3)でも(105, 103)でも、**離れ具合が同じなら同じ点数**です。一方、(5, 1)のように離れ具合が違えば点数も変わります。RoPEは、Attentionに「何文字離れているか」を自然に教えてくれるのです。足し算式の位置埋め込みのように「位置ごとの表」を持たないので、学習時より長い文章に伸ばす工夫（**RoPEの拡張**）もしやすく、長いコンテキストのLLMで重宝されています。

:::exercise ch25-q07 ch25-q08 ch25-q09
:::

## 現代版ミニGPTを組み立てる

3つの部品を使って、GPTを組み立て直します。Attentionは、第15〜16章で学んだ「QKVをまとめて作り、`scaled_dot_product_attention` で計算する」書き方にします。位置の埋め込み（`pos_emb`）はなくなり、代わりにRoPEを使います。

```python
class ModernAttention(nn.Module):
    def __init__(self, dim, n_head, block_size):
        super().__init__()
        self.n_head = n_head
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        cos, sin = rope_cache(block_size, dim // n_head)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = [t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v)]
        q, k = apply_rope(q, self.cos, self.sin), apply_rope(k, self.cos, self.sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))

class ModernBlock(nn.Module):
    def __init__(self, dim, n_head, block_size):
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(dim), RMSNorm(dim)
        self.attn = ModernAttention(dim, n_head, block_size)
        self.ffn = SwiGLU(dim, hidden=int(dim * 8 / 3))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))

class ModernGPT(nn.Module):
    def __init__(self, V, block_size, dim=64, n_head=4, n_layer=2):
        super().__init__()
        self.tok_emb = nn.Embedding(V, dim)
        self.blocks = nn.Sequential(*[ModernBlock(dim, n_head, block_size) for _ in range(n_layer)])
        self.norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, V, bias=False)
        for p in self.parameters():
            if p.dim() == 2:
                nn.init.normal_(p, std=0.02)

    def forward(self, idx, targets=None):
        x = self.blocks(self.tok_emb(idx))
        logits = self.lm_head(self.norm(x))
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

modern = lambda: ModernGPT(V, block_size=T)
results["現代版（RMSNorm＋SwiGLU＋RoPE）"] = [experiment(modern, seed) for seed in [0, 1]]
for name, rs in results.items():
    losses = [r[0] for r in rs]
    print(f"{name}：検証損失 {[round(l, 3) for l in losses]}  平均 {sum(losses) / len(losses):.3f}  パラメータ {rs[0][1]:,}")
```

```output
ベースライン（GPT-2型）：検証損失 [3.21, 3.275]  平均 3.243  パラメータ 369,677
現代版（RMSNorm＋SwiGLU＋RoPE）：検証損失 [3.284, 3.229]  平均 3.256  パラメータ 362,176
```

:::sensei
さて、結果を読もう。大事なのは、良くなったか悪くなったかより、**その差が、シードによるばらつきより大きいか**だ。

- 2つのモデルの平均の差：3.256 − 3.243 ＝ **0.013**
- 同じモデルでもシードを変えただけで：ベースラインは3.21〜3.275（幅 **0.065**）、現代版は3.229〜3.284（幅 **0.055**）

差は、ばらつきよりずっと小さい。だから結論は「**この規模の実験では、現代版の部品の効果は確認できなかった**」。がっかりするかもしれないが、これが誠実な結論だ。そして、それも立派な研究成果なんだよ。
:::

:::minato
実は、教科書を作るときに最初にこの実験をしたら、ベースラインにだけドロップアウトが入っていて、ベースラインが3.10で圧勝していたそうですね。
:::

:::sensei
そうなんだ。まさに「公平な比較の作法」を破っていた。気づいて条件をそろえたら、差は消えた。逆に言うと、**この規模では、部品の違いよりもドロップアウト（第10章）のほうがずっと効く**、という発見でもある。データが少ないときは過学習対策が一番大事、という第13章の教訓と同じだね。研究では、こういう「失敗から見つかる発見」がよくある。だから、うまくいかなかった実験も記録に残しておくんだ。
:::

:::theory 小さな実験と大きな実験
最新の部品の多くは、**大きなモデル・大量のデータ**で効果が確かめられたものです。2層・幅64・1500ステップという小さな実験では、効果がはっきり出ないこともありますし、逆に小さい規模でしか効かない工夫もあります。

だから研究者は、小さな実験で素早くアイデアを試し、**有望なものだけを大きな実験で確かめる**、という順番で進めます。第15章のスケーリング則の話を思い出してください。小さな実験の結果を、どこまで大きな規模に当てはめてよいかを考えることも、研究の大事な仕事です。
:::

:::exercise ch25-q10 ch25-q11
:::

## MoE：専門家を使い分ける

最近の大きなLLMの多くが採用している **MoE**（Mixture of Experts、専門家の混合）も、小さく作ってみましょう。

```python
class TinyMoE(nn.Module):
    def __init__(self, dim, n_experts=4, hidden=128):
        super().__init__()
        self.router = nn.Linear(dim, n_experts, bias=False)       # どの専門家に任せるか決める係
        self.experts = nn.ModuleList([SwiGLU(dim, hidden) for _ in range(n_experts)])

    def forward(self, x):
        B, T, C = x.shape
        flat = x.view(-1, C)
        gate = F.softmax(self.router(flat), dim=-1)                # 各トークンの、専門家ごとの重み
        weight, choice = gate.max(dim=-1)                          # 一番の専門家を1人だけ選ぶ（top-1）
        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            mask = choice == e
            if mask.any():
                out[mask] = weight[mask, None] * expert(flat[mask])
        self.last_choice = choice
        return out.view(B, T, C)

torch.manual_seed(0)
moe = TinyMoE(64)
x = torch.randn(2, 16, 64)
y = moe(x)
print(y.shape)
print("各専門家が担当したトークン数：", torch.bincount(moe.last_choice, minlength=4).tolist())
```

```output
torch.Size([2, 16, 64])
各専門家が担当したトークン数： [6, 6, 14, 6]
```

:::scaffold `TinyMoE` のブールマスク計算を4トークンで追う
- `weight, choice = gate.max(dim=-1)`：各トークンについて「最大確率の値 `weight`」と「選んだ専門家番号 `choice`」の**2つ**を同時に返します（例：`choice = [2, 0, 2, 1]`）。
- `mask = choice == e`：`e = 2` なら `[True, False, True, False]` の真偽マスクになります。`mask.any()` が `False`（担当ゼロ）の専門家は実行をスキップ！
- **`out[mask] = weight[mask, None] * expert(flat[mask])`**：`flat[mask]` で担当2トークン分だけ抽出して計算し（形 `[2, 64]`）、`weight[mask, None]`（形 **`[2, 1]`**）をブロードキャストで掛けてから、元の行位置へ書き戻します。
- `torch.bincount(choice, minlength=4)`：0〜3番の専門家がそれぞれ何回選ばれたか数える関数です（`minlength=4` で担当0人の専門家も表示漏れさせません）。
:::

:::math MoE（Mixture of Experts）：9ステップで「総パラメータ vs 活性パラメータ」と負荷分散を理解する
**① 解決したい具体的な問題**：モデルの知識容量（パラメータ数）を大きく増やしたいが、1トークンを生成するごとの計算量（FLOPs）は増やしたくない！

**② 普通の密（Dense）モデルの壁**：普通のTransformerではパラメータを10倍にすると、1トークンあたりの掛け算回数もそのまま10倍に跳ね上がり、推論が遅く高額になります。

**③ 新しい発想**：各ブロックのFFN（SwiGLU）を複数個（専門家 $E_1, \dots, E_N$）並べ、軽量な**ルーター**がトークンごとに上位 $k$ 人（**top-$k$**）の専門家だけを選んで計算する！

**④ 数式と記号の読み方**：
$$g = \mathrm{softmax}(W_{\text{router}} x), \qquad y = \sum_{e \in \text{Top-}k(g)} g_e \cdot E_e(x)$$
- $W_{\text{router}}$：各専門家の適性スコアを出す小さな線形層
- $g_e$：選ばれた専門家 $e$ の重み（softmax確率）
- $\text{Top-}k(g)$：スコア上位 $k$ 人（例：top-1 や top-2）だけの集合。選ばれなかった専門家は**計算を完全にスキップ**！

**⑤ 具体的な数字で「総パラメータ vs 活性パラメータ」を手計算**：
共通層（埋め込み・Attention等）が **20億**、専門家 **8人**（1人 **10億**）、**top-2** ルーティングのとき：
- **総パラメータ数（知識容量・必要なVRAM）** $= 20 + 8 \times 10 = \mathbf{100\text{億}}$
- **1トークンあたりの活性パラメータ数（計算量・速さ）** $= 20 + 2 \times 10 = \mathbf{40\text{億}}$
つまり **100億パラメータ級の知識を持ちながら、40億パラメータ級の軽さで推論**できます！（ただし全100億の重みはVRAMに待機させる必要がある点に注意！）

**⑥ 負荷の偏り（ルーティング崩壊）と負荷分散損失**：
普通に学習すると「たまたま最初によく呼ばれた1〜2人の専門家だけが急速に賢くなり、ルーターが全員分をその専門家へ送り続けて他の専門家が死んでしまう」現象が起きます。上の出力でも `[6, 6, 14, 6]` と偏りが起きていますね。これを防ぐため、各専門家の担当割合が均等からズレるほどペナルティを足す**負荷分散の補助損失（load balancing loss）**を加えます。

**⑦ Pythonでの最小イメージ**：
```python no-run
# 1トークンあたりの計算コスト ＝ 共通層 ＋ top_k × 専門家1人分
total_params  = 20 + 8 * 10   # 100億（メモリを支配）
active_params = 20 + 2 * 10   #  40億（推論速度を支配）
```

**⑧ トレードオフの整理**：「計算は軽いが、メモリ（VRAM）は総パラメータ分しっかり必要」。病院に各科の専門医が全員待機していて、患者ごとに担当医1〜2人だけが診察するイメージです。

**⑨ 最新モデルでの活躍**：Mixtral・DeepSeek・Qwen3-MoE など、近年の最先端オープンLLMの多くがこのMoE構造を採用しています！
:::

:::exercise ch25-q12 ch25-q13
:::

## 最新研究の地図

ここまでで、あなたは現代のLLMの主要な部品を、すべて自分の手で書いたことになります。最後に、この先の研究の世界を、地図として眺めておきましょう。どれも、この教科書で学んだことの延長線上にあります。

:::theory 長いコンテキスト
何十万〜何百万トークンを一度に読むLLMが登場しています。課題は、Attentionの計算とKVキャッシュのメモリが長さとともに増えること（第16章）。RoPEの拡張、GQA、FlashAttention、一部のトークンだけに注目する**疎なAttention**などを組み合わせて実現しています。
:::

:::theory 推論モデルと「考える時間」
答える前に長く考える**推論モデル**は、推論のとき（テスト時）に多くの計算（トークン）を使うほど賢くなる、という性質を利用しています（**テスト時の計算のスケーリング**）。第22章で触れた「答えが確かめられる問題での強化学習（RLVR）」で、考え方そのものを学ばせます。

GRPOの中心にあるのは、驚くほど単純な計算です。同じ問題に何通りも答えさせ、それぞれの報酬が**グループの平均よりどれだけ良いか**（アドバンテージ）で、その答えを強めたり弱めたりします。

```python
rewards = torch.tensor([1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0])   # 8通りの答えの正誤
advantage = (rewards - rewards.mean()) / (rewards.std() + 1e-6)
print("グループの平均：", rewards.mean().item())
print("アドバンテージ：", [round(a, 2) for a in advantage.tolist()])
```

```output
グループの平均： 0.375
アドバンテージ： [1.21, -0.72, -0.72, 1.21, 1.21, -0.72, -0.72, -0.72]
```

正解した答えはプラス（強める）、間違えた答えはマイナス（弱める）。平均と比べるので、「全員正解」の簡単な問題や「全員不正解」の難しすぎる問題からは、何も学びません（アドバンテージが0になる）。ちょうどいい難しさの問題から学ぶ、よくできた仕組みです。
:::

:::theory Transformer以外の選択肢
Attentionの計算量が長さの2乗で増えるのを避けるため、**状態空間モデル**（SSM、代表例はMamba）のように、RNN（第9章のMLPを時間方向にくり返し使うような仕組み）の考え方を現代的に作り直したモデルも研究されています。過去の情報を、決まった大きさの「状態」に圧縮して持ち歩くので、長さに比例した計算で済みます。Transformerと組み合わせた**ハイブリッド**のモデルも登場しています。
:::

:::theory マルチモーダル
画像を小さな正方形（パッチ）に切り分け、各パッチを1つの「トークン」としてベクトルにすれば、Transformerは文章と同じように画像も扱えます（Vision Transformer）。画像のトークンと文章のトークンを並べて入力すれば、画像について会話するLLMになります。音声や動画も同じ発想です。第2章の「何でもトークンにする」が、ここまで広がるのです。
:::

:::theory 解釈可能性
LLMの中で何が起きているのかを調べる研究を **解釈可能性**（interpretability）と言います。第13章でヘッドの注目の仕方を可視化したのは、その入口です。特定の概念に反応するニューロンや、ある処理を担う回路を見つけたり、中間の層のベクトルから「何を考えているか」を読み取ったり（プロービング）します。安全なAIを作るためにも、とても重要な分野です。
:::

:::theory 蒸留
大きなモデル（先生）の出力の確率を、小さなモデル（生徒）にまねさせて学習させる方法を **蒸留**（distillation）と言います。正解の1トークンだけでなく、先生の「2位、3位の候補への確率」からも学べるので、小さなモデルが効率よく賢くなります。第3章の「確率の分布」そのものが、教材になるわけです。
:::

:::try 自分で部品を1つずつ試す
3つの部品を一度に入れると、どれが効いたのか分かりません。研究では、1つずつ入れたり外したりして、効果を切り分けます（**アブレーション**）。`ModernBlock` の `RMSNorm` を `nn.LayerNorm` に戻す、`SwiGLU` を第12章の `FeedForward` に戻す、などして、どの部品がどれくらい効いているか調べてみましょう。結果を表にまとめれば、立派な研究ノートです。
:::

:::paper RoFormer（複素数＆`rotate_half`）・MoE 補助損失・GRPO の完全式
最新のアーキテクチャ・推論モデル論文でそのまま出てくる3つの数式を、この章のコードと結びつけておきます。

**① RoPE の複素数表記（RoFormer）と Hugging Face の `rotate_half`**
2次元座標 $(x_1, x_2)$ を複素数 $x_1 + i x_2$ とみなすと、回転はオイラーの公式 $e^{im\theta} = \cos(m\theta) + i\sin(m\theta)$ を掛けるだけになり、論文では簡潔に $f(q, m) = q\, e^{im\theta}$ と書かれます（`i` は $i^2 = -1$ の虚数単位）。
また、Hugging Face の `modeling_llama.py` や `modeling_qwen2.py` では、隣り合う `(0::2, 1::2)` のペアではなく **前半半分と後半半分** のペア `(x[:d/2], x[d/2:])` で同じ回転をするため、次の **`rotate_half`** を使います（内積の結果は数学的に完全一致！）。

```python no-run
# Hugging Face 公式実装（Llama / Qwen2 等）の定番パターン
def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]    # 前半半分
    x2 = x[..., x.shape[-1] // 2 :]    # 後半半分
    return torch.cat((-x2, x1), dim=-1)
# apply_rotary_pos_emb: (q * cos) + (rotate_half(q) * sin)
```

**② MoE の負荷分散補助損失（Load Balancing Loss）**
専門家数を $N$、あるバッチ内で専門家 $i$ に**実際に振り分けられたトークン割合**を $f_i$、ルーターが出した**平均確率**を $P_i$ とすると、Switch Transformer / Mixtral 系の補助損失は次式です。

$$\mathcal{L}_{\text{aux}} = \alpha \cdot N \sum_{i=1}^{N} f_i \cdot P_i$$

全員が完全に均等（$f_i = P_i = 1/N$）なら $N \sum (1/N)^2 = 1.0$ で最小になり、特定の1人に集中するほど（例：$f_1 = 1, P_1 = 1$）値が $N$ 倍まで跳ね上がって罰金が効きます！

**③ GRPO（DeepSeekMath / DeepSeek-R1）の完全な目的関数**
第22章の PPO から **Critic（Value モデル）を丸ごと削除**し、同じ質問に対するグループ $G$ 個の出力 $\{o_1, \dots, o_G\}$ の報酬平均・標準偏差でアドバンテージ $\hat{A}_i = \frac{r_i - \mathrm{mean}(r)}{\mathrm{std}(r)}$ を作るのが GRPO です。

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\left[\frac{1}{G}\sum_{i=1}^{G}\left(\min\!\big(r_{i}(\theta)\hat{A}_i,\; \mathrm{clip}(r_{i}(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_i\big) - \beta\, D_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}})\right)\right]$$

ここで $r_i(\theta) = \pi_\theta(o_i \mid q) / \pi_{\text{old}}(o_i \mid q)$ は新旧の確率比です。Critic モデル分の巨大な VRAM を丸ごと節約できるため、推論モデルの学習が一気に広まりました。
:::

:::warn よくあるつまずき
- **RoPEで形のエラー**：`head_size`（`dim // n_head`）が**偶数**でないと、2つずつのペアが作れません。
- **現代版のほうが損失が悪い**：小さな規模や短い学習では、そういうこともあります。学習率など、ハイパーパラメータは部品ごとに最適な値が違うこともあるので、それぞれで少し調整するのが本当は公平です。
- **MoEで一部の専門家が全然使われない**：負荷の偏りです。ルーターの出力に、偏りを罰する損失を足すのが一般的な対策です。
:::

:::exercise ch25-q14 ch25-q15
:::

:::checklist
- RMSNorm・SwiGLU・RoPEをそれぞれ自分で実装した
- RoPEで、点数が相対位置だけで決まることを確かめた
- 現代版ミニGPTを組み立て、ベースラインと公平に比べた
- 差がシードのばらつきより大きいかを考えて、結論を書いた
- MoEのルーティングと負荷の偏りを観察した
- GRPOのアドバンテージを計算した
:::

:::recap
- 現代のLLMは、**RMSNorm**・**SwiGLU**・**RoPE**など、GPT-2から少しずつ改良された部品を使う
- **RoPE**は、QueryとKeyを位置に応じて回転させ、点数を**相対位置**で決まるようにする
- 比較実験は、**部品以外をそろえ**、**複数のシード**でばらつきと差を比べる
- **MoE**は、ルーターがトークンを一部の専門家に振り分ける。大きいのに計算は軽い
- 研究の地図：長いコンテキスト・推論モデル（RLVR・GRPO）・SSM・マルチモーダル・解釈可能性・蒸留
:::

:::sensei
キミはもう、論文を読んで「それ、自分のGPTに入れて試せるな」と思える人になった。次はいよいよ最終章。卒業制作のテーマを決めて、2030年までの地図を描こう。ここまで来たキミなら、どこへでも行ける。
:::
