{"title": "実践：原論文を丸ごと解剖する", "short": "原論文を丸ごと解剖する", "subtitle": "数式・アルゴリズム・実験表・公式コードまで、arXiv論文を自力で読み切る", "time": "2〜3時間", "env": "cpu", "level": 4, "builds": "6つの純Python検証スクリプトで、論文の数式・Multi-Head/Cross-Attention・DPO/GRPO・FlashAttentionのAlgorithm 1・pass@kとElo・Hugging Faceのrotate_halfをすべて動かして1対1で確かめる", "theory": ["論文のIMRaD構造と英語の定型略語（w.r.t.・i.i.d.・w/oなど）", "論文数式をPythonへ翻訳する5つの型", "Attention Is All You Need（2017）のMethod節の解剖", "LoRA・DPO・GRPOのMethod節の解剖", "擬似コード（Algorithm 1）の読み方：オンライン softmax", "ベンチマーク表・アブレーション表の批判的監査", "教科書 ↔ nanoGPT ↔ Hugging Face 公式コードの対応表"], "python": ["純Pythonでの行列・Attention・オンライン softmax 実装", "`math.comb` で `pass@k` を計算", "`rotate_half` と `repeat_kv` の等価検証", "最小の `einsum` トレース"]}

:::goal
第26章までで、あなたはLLMを作る・鍛える・測る・公開する一通りの技術を身につけました。この章は、**「この教材だけで本物のarXiv論文が読める」**を実証する仕上げの実践章です。数学やPyTorchが少し苦手なままでも迷わないよう、①英語の骨格、②数式、③擬似コード（`Algorithm 1`）、④実験結果表、⑤公式コード（`nanoGPT` / Hugging Face）を、**すべて純Pythonの実行コード（GPU不要）**と1対1で結びつけながら丸ごと解剖します。
:::

:::review-bridge これまで（第1〜26章）の道具がここに集結！
- **第5・6・7・10章**：期待値 $\mathbb{E}$・対数・転置・行ベクトル流儀・連鎖律・AdamW の式。
- **第11・12・15・16章**：Scaled Dot-Product Attention・`MultiHead`・Chinchilla・オンライン softmax。
- **第19・20・22・25章**：LoRA・信頼区間・`pass@k`・DPO・PPO/GRPO・RoPE・MoE。

この章のコードはすべて **Python標準ライブラリだけ** で動きます。Colabでも手元のPCでも、今すぐ実行して確認できます！
:::

:::minato
いざ arXiv の英語PDFを開くと、見た瞬間に数式と表と `Algorithm 1` が並んでいて、どこから読めばいいか分からなくなっちゃいます……。
:::

:::sensei
怖がる必要はない！ 論文は「最初から順番に読む小説」ではなく、**「決められた部屋に決められた家具が置かれている設計図」**なんだ。今日は6つの部屋を、全部ミニチュアのPythonコードに翻訳しながら探検しよう。
:::

## 論文の構造（IMRaD）と英語の定型表現

ほとんどのLLM論文は **IMRaD**（導入・手法・結果・考察）と呼ばれる同じ見取り図で書かれています。

| 節（英語） | 置いてあるもの | 1回目の読み方（10分） |
|---|---|---|
| **Abstract**（要旨） | 何を主張し、どれくらい良くなったか | 「**主張（Claim）**」を1文でメモする |
| **1. Introduction** | 既存手法の弱点と、この論文の貢献（Contributions） | 箇条書きの貢献を2〜3個だけ拾う |
| **2. Method / Architecture** | 提案モデルの図・数式・`Algorithm 1` | 記号を全部覚えず、入力と出力の**形**だけ追う |
| **3. Experiments / Results** | 条件・ベンチマーク表・アブレーション表 | 表の**太字・`↑`/`↓`・パラメータ数・`w/o`**を監査する |
| **4. Limitations / Conclusion** | うまくいかなかった条件・限界 | 著者が正直に書いた弱点こそ一番のヒント！ |

:::paper 英語論文で説明なしに出てくる定型略語ベスト10
| 略語 | 元の英語 | 日本語での読み方 |
|---|---|---|
| **w.r.t.** | with respect to | 〜に関して（例：$\theta$ w.r.t. 微分） |
| **i.i.d.** | independent and identically distributed | 互いに独立で同じ分布から引いたデータ |
| **s.t.** | such that | 〜という条件を満たすように |
| **w/o** | without | 〜なしで（アブレーション表の定番） |
| **e.g. / i.e.** | for example / that is | たとえば / すなわち（言い換え） |
| **cf.** | confer | 〜を参照・比較せよ |
| **resp.** | respectively | それぞれ順に（2つの並びを対応させる） |
| **SOTA** | State-Of-The-Art | その時点での世界最高性能 |
| **et al.** | et alia | 〜ら（共著者が3人以上のときの略記） |
| **a.k.a.** | also known as | 別名・〜としても知られる |
:::

:::sensei
要旨（Abstract）で「We achieve SOTA performance while reducing memory by 50%!」と書いてあっても、鵜呑みにしないのが研究者の読み方だ。必ず Experiments 節で「何と比べたか？ 同じ条件か？」を突き合わせよう。
:::

:::exercise ch27-q01 ch27-q02
:::

## 数式をPythonへ翻訳する5つの型

論文の数式が読めない最大の原因は、記号を「英語の文」や「Pythonのコード」に直さずに眺めてしまうことです。次の5つの型さえ押さえれば、LLM論文の数式の大半は数行のPythonに見えてきます。

| 論文の数式 | 意味 | Python での翻訳 |
|---|---|---|
| $X \in \mathbb{R}^{B \times T \times d}$ | 3次元の実数テンソル | `X.shape == (B, T, d)` |
| $\mathbb{E}_{x \sim \mathcal{D}}[f(x)]$ | データ $\mathcal{D}$ 上での平均 | `sum(f(x) for x in data) / len(data)` |
| $i^* = \arg\min_i f(i)$ | 値を最小にする**番号（位置）** | `min(range(len(ys)), key=lambda i: ys[i])` |
| $\|W\|_F = \sqrt{\sum_{i,j} W_{i,j}^2}$ | フロベニウスノルム（全要素2乗和の平方根） | `math.sqrt(sum(v*v for row in W for v in row))` |
| $\mathbb{I}[\text{条件}]$ / $A \odot B$ | 条件が真なら `1` 偽なら `0` / 要素積 | `1 if cond else 0` / `[a * b for a, b in zip(A, B)]` |

実際に純Pythonで5つの型を一気に検算してみましょう。

```python
import math

xs = [3.0, -2.0, 5.0]
losses = [2.4, 0.8, 1.5]
W = [[3.0, 0.0], [0.0, 4.0]]

# 1. 期待値 E[x^2]（データ平均）
exp_sq = sum(x * x for x in xs) / len(xs)
# 2. argmin（最小値 0.8 ではなく、その位置 1 を返す！）
best_idx = min(range(len(losses)), key=lambda i: losses[i])
# 3. フロベニウスノルム ||W||_F
frob = math.sqrt(sum(v * v for row in W for v in row))
# 4. アダマール積（要素ごとの掛け算）
hadamard = [a * b for a, b in zip([1, 2, 3], [10, 20, 30])]
# 5. 指示関数 I[x > 0]
indicators = [1 if x > 0 else 0 for x in xs]

print(f"E[x^2] = {exp_sq:.2f}")
print(f"min = {losses[best_idx]}, argmin = {best_idx}")
print(f"||W||_F = {frob:.1f}")
print(f"hadamard = {hadamard}")
print(f"I[x > 0] = {indicators}")
```

```output
E[x^2] = 12.67
min = 0.8, argmin = 1
||W||_F = 5.0
hadamard = [10, 40, 90]
I[x > 0] = [1, 0, 1]
```

:::tip 迷ったら「添字の小さい例」を代入する
$\sum_{i=1}^N$ や $\mathbb{E}$ を見たら、$N = 2$ や $N = 3$ にして紙かPythonに書き下すだけで、霧が一気に晴れます。また、`min` は**最小値そのもの**、`argmin` は**最小値を与える場所（インデックスやパラメータ $\theta$）**という違いは論文で最頻出の引っ掛けポイントです！
:::

:::exercise ch27-q03 ch27-q04
:::

## 実戦①：Attention Is All You Need（2017）を解剖する

いよいよ本物の名作論文（Vaswani et al., 2017, arXiv:1706.03762）の核となる2つの式を解剖します。

$$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$
$$\mathrm{MultiHead}(Q, K, V) = \mathrm{Concat}(\mathrm{head}_1, \dots, \mathrm{head}_h)\, W^O$$

第11〜12章で作った GPT（Decoder-Only）との違いは**2点だけ**です。

1. **Encoder-Decoder 構造**：翻訳元の文を読む **Encoder**（未来も過去も全部見る双方向 Attention）と、訳文を1語ずつ出す **Decoder**（未来を隠す因果マスクつき）の2塔構成です。
2. **Cross-Attention**：Decoder の途中にある Attention では、$Q$ が訳文側（長さ $T_q$）、$K$ と $V$ が原文側（長さ $T_k$）から来ます。そのためスコア行列の形は正方形ではなく **`[T_q, T_k]`** になります。

純Pythonで、①Cross-Attention（$T_q = 2, T_k = 3$）、②2ヘッドの `Concat` → `W^O`、③系列長 $T$ が増えたときの計算量 $O(T^2)$ の伸びを確かめてみましょう。

```python
import math

def matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]

def transpose(A):
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]

def softmax_row(row):
    m = max(row)
    exps = [math.exp(v - m) for v in row]
    s = sum(exps)
    return [e / s for e in exps]

# Cross-Attention: T_q = 2, T_k = 3, d_k = 2（マスクなし）
Q = [[1.0, 0.0], [0.0, 1.0]]
K = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
V = [[10.0, 0.0], [0.0, 20.0], [5.0, 5.0]]

scores = matmul(Q, transpose(K))  # 形 [2, 3]
scaled = [[v / math.sqrt(2) for v in row] for row in scores]
weights = [softmax_row(row) for row in scaled]
out_head1 = matmul(weights, V)    # 形 [2, 2]

# MultiHead の Concat イメージ（head1 と head2 を横につなぐ -> [2, 4]）
out_head2 = [[v * 0.1 for v in row] for row in out_head1]
concat = [h1 + h2 for h1, h2 in zip(out_head1, out_head2)]
W_O = [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]  # [4, 2]
mha_out = matmul(concat, W_O)     # [2, 2]

print("Cross-Attention scores shape:", len(scores), "x", len(scores[0]))
print("weight row 0:", [round(w, 3) for w in weights[0]])
print("concat shape:", len(concat), "x", len(concat[0]), "-> W_O out:", [[round(v, 2) for v in r] for r in mha_out])
for T in [100, 200, 400]:
    print(f"T={T:3d}: T^2 = {T*T:6d} (x{(T//100)**2} vs T=100)")
```

```output
Cross-Attention scores shape: 2 x 3
weight row 0: [0.401, 0.198, 0.401]
concat shape: 2 x 4 -> W_O out: [[6.62, 6.56], [4.38, 11.03]]
T=100: T^2 =  10000 (x1 vs T=100)
T=200: T^2 =  40000 (x4 vs T=100)
T=400: T^2 = 160000 (x16 vs T=100)
```

:::sensei
ほら！ Cross-Attention も「$Q$ の行数 $T_q$ × $K$ の行数 $T_k$」の表を作るだけで、GPTの Self-Attention と本質はまったく同じだったね。そして $T$ が2倍になると $T^2$ は **4倍**、4倍になると **16倍** に増える。論文の「quadratic complexity（2乗の計算量）」はこのことを指しているんだ。
:::

:::exercise ch27-q05 ch27-q06
:::

## 実戦②：LoRA・DPO・GRPOのMethod節を解剖する

事後学習（Post-Training）の論文では、**「①何が固定（凍結）で何が学習対象か」「②損失の重みやクリップで暴走をどう防ぐか」**の2点だけを追うと構造が一気にクリアになります。

- **LoRA**（arXiv:2106.09685）：$h = W_0 x + \frac{\alpha}{r} B A x$。$W_0$ は凍結、$A \sim \mathcal{N}(0, \sigma^2), \; B = 0$。
- **DPO**（arXiv:2305.18290）：勾配の重みは $\sigma(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w))$。「間違えているペアほど強く直す」仕組みです。
- **PPO / GRPO**（arXiv:2402.03300 / DeepSeek-R1）：確率比 $r_t = \pi_\theta / \pi_{\text{old}}$ を $[1-\epsilon, 1+\epsilon]$ に閉じ込め、GRPO は Critic モデルを丸ごと外してグループ平均でアドバンテージ $\hat{A}_i$ を作ります。

実際に純Pythonで、DPOの勾配重みと PPO/GRPO のクリップ目的関数を動かして確かめましょう。

```python
import math

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

# DPO の勾配重み sigma(r_l - r_w): 良い答え y_w が負けているほど 1 に近づく！
for rw, rl, label in [(0.0, 0.0, "初期状態"), (2.0, -2.0, "十分学習済み"), (-1.0, 2.0, "まだ逆転中")]:
    w = sigmoid(rl - rw)
    print(f"DPO [{label}] r_w={rw:+.1f}, r_l={rl:+.1f} -> 勾配重み = {w:.3f}")

# PPO / GRPO のクリップ目的関数
def clipped_obj(ratio, adv, eps=0.2):
    unclipped = ratio * adv
    clipped = max(1.0 - eps, min(1.0 + eps, ratio)) * adv
    return min(unclipped, clipped)

print("PPO (A=+2.0, r=1.5):", round(clipped_obj(1.5, 2.0), 2), "(生値 3.0 -> 頭打ち!)")
print("PPO (A=+2.0, r=1.1):", round(clipped_obj(1.1, 2.0), 2), "(範囲内なのでそのまま)")
print("PPO (A=-2.0, r=0.5):", round(clipped_obj(0.5, -2.0), 2), "(生値 -1.0 -> -1.6で抑制)")
```

```output
DPO [初期状態] r_w=+0.0, r_l=+0.0 -> 勾配重み = 0.500
DPO [十分学習済み] r_w=+2.0, r_l=-2.0 -> 勾配重み = 0.018
DPO [まだ逆転中] r_w=-1.0, r_l=+2.0 -> 勾配重み = 0.953
PPO (A=+2.0, r=1.5): 2.4 (生値 3.0 -> 頭打ち!)
PPO (A=+2.0, r=1.1): 2.2 (範囲内なのでそのまま)
PPO (A=-2.0, r=0.5): -1.6 (生値 -1.0 -> -1.6で抑制)
```

:::paper 論文の Method 節を3分で読むコツ
1. **記号の対応表を自分で余白に書く**：$\pi_\theta$ ＝今のモデル、$\pi_{\text{ref}}$ ＝元のモデル、$y_w/y_l$ ＝chosen/rejected、$r_t$ ＝新旧確率比。
2. **「なぜその項があるか」を消して想像する**：$\min(\dots, \mathrm{clip}(\dots))$ を外したら更新が暴走する、$D_{\mathrm{KL}}$ を外したら報酬ハッキングが起きる。1つずつ消すと設計意図が丸見えになります！
:::

:::exercise ch27-q07 ch27-q08
:::

## 実戦③：Algorithm 1（FlashAttention）を動かす

論文に四角い枠で載っている **`Algorithm 1`**（擬似コード）は、そのまま Python の `for` 文に直せます。読み方の約束事はたった3つだけです。

| 擬似コードの書き方 | 意味 | Python |
|---|---|---|
| **Input / Output** | 関数の引数と戻り値 | `def f(...): ... return ...` |
| $m \leftarrow \max(m, \tilde{m})$ | 代入・更新 | `m = max(m, m_tilde)` |
| **for** $j = 1$ **to** $T_c$ **do** | ブロック（タイル）のループ（論文は1始まりが多い！） | `for block in blocks:` |

第16章で登場した **FlashAttention**（arXiv:2205.14135）の核心である「オンライン safe softmax」の擬似コードを追ってみましょう。

```text
Algorithm 1 (Online Safe Softmax の骨格)
Input:  ブロックに分割されたスコア列 [B_1, B_2, ...]
1: m <- -inf, l <- 0
2: for j = 1 to T_c do
3:   m_j <- max(B_j)
4:   l_j <- sum(exp(B_j - m_j))
5:   m_new <- max(m, m_j)
6:   l <- exp(m - m_new) * l + exp(m_j - m_new) * l_j
7:   m <- m_new
8: end for
Output: (m, l)   // 全体の最大値 m と、exp(x - m) の合計 l
```

これをそのまま Python にして、全要素を一気に計算した普通の softmax と小数第10位まで一致するか検証しましょう！

```python
import math

def online_softmax_stats(blocks):
    m = float("-inf")
    l = 0.0
    for block in blocks:
        m_j = max(block)
        l_j = sum(math.exp(x - m_j) for x in block)
        m_new = max(m, m_j)
        # 初回 m == -inf のとき exp(-inf - m_new) == 0.0 になる
        l = math.exp(m - m_new) * l + math.exp(m_j - m_new) * l_j
        m = m_new
    return m, l

scores = [2.0, 4.0, 6.0, 3.0]
blocks = [scores[:2], scores[2:]]

m_all, l_all = online_softmax_stats(blocks)
probs_online = [math.exp(x - m_all) / l_all for x in scores]

# 通常の全体 safe softmax（検算用）
m_ref = max(scores)
exps_ref = [math.exp(x - m_ref) for x in scores]
probs_ref = [e / sum(exps_ref) for e in exps_ref]

print(f"m_all = {m_all:.1f}, l_all = {l_all:.6f}")
print("online:", [round(p, 6) for p in probs_online])
print("exact :", [round(p, 6) for p in probs_ref])
print("max diff < 1e-12?", max(abs(a - b) for a, b in zip(probs_online, probs_ref)) < 1e-12)
```

```output
m_all = 6.0, l_all = 1.203438
online: [0.015219, 0.112457, 0.830953, 0.041371]
exact : [0.015219, 0.112457, 0.830953, 0.041371]
max diff < 1e-12? True
```

:::minato
おおー！ `Algorithm 1` の7行がそのままPythonの7行になりました！ これなら「1つのブロックしか覚えていない」のに、最後の答えは完全一致ですね！
:::

:::sensei
そのとおり。擬似コードは「添字が1始まり」「`←` が `=`」という方言があるだけで、中身はキミが書いているPythonと同じなんだ。`Algorithm 1` を見つけたら、まず小さなリスト（4要素・2ブロック）を手かPythonで流し込んでみよう。
:::

:::exercise ch27-q09 ch27-q10
:::

## 実戦④：実験結果表とアブレーション表を監査する

論文の要旨を信じる前に、必ず「実験結果表（Table 1 / Ablation）」を監査します。次の**架空の論文の実験表**を例に、どこをチェックすべきか見てみましょう。

| Model | Active Params | PPL ↓ (WikiText-2) | MMLU ↑ (5-shot) | GSM8K ↑ | HumanEval ↑ (`pass@1`) |
|---|---|---|---|---|---|
| Baseline-A (Dense) | 7.0B | 6.82 | 52.1 ± 0.4 | 31.0 | 24.4 |
| Baseline-B (MoE) | 7.0B (total 22B) | 6.40 | 55.4 | 35.5 | 28.0 |
| **Proposed-X (Ours)** | 7.0B (total 28B) | **6.18** | **57.2** | **38.8** | **30.5** |
| Proposed-X w/o RoPE | 7.0B (total 28B) | 6.65 | 54.0 | 33.2 | 26.8 |
| Proposed-X w/o AuxLoss | 7.0B (total 28B) | 6.51 | 54.9 | 34.1 | 27.1 |

**プロの監査チェック（この表から言えること／言えないこと）**：
1. **`↑` / `↓` の向き**：PPL は低いほど良い（`6.18` が最良）、MMLU/GSM8K/HumanEval は高いほど良い。
2. **パラメータの公平性**：Active Params は 7.0B で揃っていますが、**総パラメータ数（VRAM容量）が Dense 7B → Baseline-B 22B → Proposed-X 28B と4倍に増えています！** 「同じメモリで勝った」とは言えません。
3. **誤差幅（`±`）とシード数**：Baseline-A にだけ `± 0.4` があり、Proposed-X の改善幅がノイズを超えているか（有意か）判断しにくいです。
4. **アブレーション（`w/o`）の確認**：`Proposed-X` から RoPE を抜くと PPL が `6.18 → 6.65`（+0.47 悪化）、AuxLoss を抜くと `6.51`（+0.33 悪化）しており、この2つの部品は確かに効いています。

さらに、表によく載る `pass@k`（HumanEval等）と **Elo勝率**（Chatbot Arena等）を純Pythonで計算して、数字の感覚を確かめておきましょう。

```python
import math

def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)

def elo_win_prob(r_a, r_b):
    return 1.0 / (1.0 + 10.0 ** ((r_b - r_a) / 400.0))

print(f"n=4, c=1 のとき pass@1 = {pass_at_k(4, 1, 1):.3f}, pass@2 = {pass_at_k(4, 1, 2):.3f}")
print(f"n=10, c=2 のとき pass@1 = {pass_at_k(10, 2, 1):.3f}, pass@5 = {pass_at_k(10, 2, 5):.3f}")
print(f"Elo差 +50  の予想勝率 = {elo_win_prob(1250, 1200):.3f}")
print(f"Elo差 +200 の予想勝率 = {elo_win_prob(1400, 1200):.3f}")
print(f"Elo差 +400 の予想勝率 = {elo_win_prob(1600, 1200):.3f}")
```

```output
n=4, c=1 のとき pass@1 = 0.250, pass@2 = 0.500
n=10, c=2 のとき pass@1 = 0.200, pass@5 = 0.778
Elo差 +50  の予想勝率 = 0.571
Elo差 +200 の予想勝率 = 0.760
Elo差 +400 の予想勝率 = 0.909
```

:::exercise ch27-q11 ch27-q12
:::

## 教科書 ↔ nanoGPT ↔ Hugging Face 公式コードの翻訳

論文の公開GitHub（`nanoGPT` や `transformers` の `modeling_llama.py` / `modeling_qwen2.py`）を開くと、名前や書き方が少しだけ違いますが、中身はあなたが作ったミニGPTと**同じ**です。

| 役割 | この教科書（第12・15・25章） | `nanoGPT`（`model.py`） | HF `modeling_llama.py` / `qwen2.py` |
|---|---|---|---|
| 埋め込み幅 | `n_embd` | `config.n_embd` | `config.hidden_size` |
| 層数 | `n_layer` | `config.n_layer` | `config.num_hidden_layers` |
| Q / K / V ヘッド | `n_head` | `config.n_head` | `num_attention_heads` / `num_key_value_heads` |
| QKV 計算 | `c_attn`（結合） | `c_attn`（結合） | `q_proj`, `k_proj`, `v_proj`（分離） |
| 位置回転（RoPE） | `(0::2, 1::2)` ペア回転 | （GPT-2は学習 `wpe`） | `rotate_half`（前半/後半ペア回転） |
| GQA 複製 | — | — | `repeat_kv(k, n_rep)` |
| SwiGLU FFN | `w1`, `w3`, `w2` | （GPT-2は GELU MLP） | `gate_proj`, `up_proj`, `down_proj` |

最後に、公式コードで最初につまずきやすい3つのテクニック（①`rotate_half` と教科書の RoPE の内積一致、②GQA の `repeat_kv`、③`einsum` のループ翻訳）を純Pythonで動かして確認しましょう！

```python
import math

# ① 教科書の (0::2, 1::2) 回転 vs HF の rotate_half（前半/後半）回転
def rope_interleaved(x, theta):
    out = [0.0] * len(x)
    for i in range(0, len(x), 2):
        c, s = math.cos(theta[i // 2]), math.sin(theta[i // 2])
        out[i] = x[i] * c - x[i + 1] * s
        out[i + 1] = x[i] * s + x[i + 1] * c
    return out

def rope_hf_half(x, theta):
    half = len(x) // 2
    x1, x2 = x[:half], x[half:]
    rot_half = [-v for v in x2] + x1  # rotate_half(x) = cat(-x2, x1)
    cos = [math.cos(t) for t in theta] * 2
    sin = [math.sin(t) for t in theta] * 2
    return [a * c + r * s for a, r, c, s in zip(x, rot_half, cos, sin)]

# 並べ替えの対応だけそろえて比較：q = [q0, q1, q2, q3] <-> [q0, q2, q1, q3]
q_inter = [1.0, 2.0, -1.0, 0.5]
k_inter = [0.5, -1.0, 2.0, 1.5]
q_half = [q_inter[0], q_inter[2], q_inter[1], q_inter[3]]
k_half = [k_inter[0], k_inter[2], k_inter[1], k_inter[3]]
thetas_q = [0.3, 0.03]
thetas_k = [0.1, 0.01]

dot_inter = sum(a * b for a, b in zip(rope_interleaved(q_inter, thetas_q), rope_interleaved(k_inter, thetas_k)))
dot_half = sum(a * b for a, b in zip(rope_hf_half(q_half, thetas_q), rope_hf_half(k_half, thetas_k)))
print(f"RoPE 内積: 教科書方式={dot_inter:.6f}, HF方式={dot_half:.6f}, 一致? {abs(dot_inter - dot_half) < 1e-12}")

# ② repeat_kv（GQAで2個のKVヘッドを2回ずつ複製して4個に見せる）
kv_heads = [[10, 11], [20, 21]]
repeated = [h for h in kv_heads for _ in range(2)]
print("repeat_kv (n_rep=2):", repeated)

# ③ einsum "td,d->t"（各行とベクトル d の内積）の翻訳
X = [[1, 2], [3, 4], [5, 6]]
w = [10, 20]
einsum_out = [sum(X[t][d] * w[d] for d in range(len(w))) for t in range(len(X))]
print('einsum "td,d->t":', einsum_out)
```

```output
RoPE 内積: 教科書方式=-3.167185, HF方式=-3.167185, 一致? True
repeat_kv (n_rep=2): [[10, 11], [10, 11], [20, 21], [20, 21]]
einsum "td,d->t": [50, 110, 170]
```

:::try arXiv の実論文を1本「卒業テスト」で読んでみよう！
ここまで動かしたあなたなら、もう本物の論文を読めます！ [付録K 論文読解ハンドブック](k-paper-guide.html)を手元に開いて、第26章のリストから1本（おすすめは *LoRA* か *DPO*、または *FlashAttention*）を選び、①Abstract の主張、②Method の中心式1本、③`Algorithm` か公式コード1関数、④Experiments 表の注意点1つを自分のノートに書き出してみましょう。
:::

:::exercise ch27-q13 ch27-q14
:::

:::checklist
- 論文の IMRaD 構造と頻出の英語略語（`w.r.t.`・`w/o`・`i.i.d.` など）を読める
- $\mathbb{R}$・$\mathbb{E}$・$\arg\min$・$\|W\|_F$・$\odot$ を Python コードに翻訳できる
- *Attention Is All You Need* の Cross-Attention と $O(T^2)$ を確認した
- LoRA / DPO / PPO / GRPO の Method 節の設計意図を数式と数値で追えた
- `Algorithm 1`（オンライン safe softmax）を純Pythonで再現して検算した
- 結果表・アブレーション表の公平性（総パラメータ・誤差幅・`↑`/`↓`）を監査した
- 教科書 ↔ `nanoGPT` ↔ Hugging Face（`rotate_half` / `repeat_kv` / `einsum`）を対応づけられた
:::

:::recap
- 論文は **Abstract → Method → Experiments → Limitations** の順に3回に分けて読む
- 読めない数式は **小さな添字（$N=2, 3$）と純Python** に落とせば必ず解ける
- **`Algorithm 1`** は「1始まり添字・`←` 代入」を直せばそのままループになる
- 実験表は **主張と証拠のズレ**（総パラメータ・誤差幅・`w/o`・`↑`/`↓`）を必ず監査する
- 公式コード（`nanoGPT` / HF）は名前が違うだけで、中身はこの教科書のGPTと同じ
:::

:::sensei
完走おめでとう、ミナト！ 🥁ドコドコドコドコ、ドン！ 最初は「`print` は分かるけど数学もPyTorchの応用もちょっと……」と言っていたキミが、今や arXiv の原論文をコードに落として、表のズルまで見抜ける読者になった。さあ、好きな論文を開いて、研究の旅を楽しんでおいで！
:::
