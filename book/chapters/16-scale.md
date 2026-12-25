{"title": "速く・大きく：推論と学習の工学", "short": "推論と学習の工学", "subtitle": "KVキャッシュ、賢いサイコロ、メモリの節約術、そして何百枚ものGPU", "time": "2時間", "env": "cpu", "level": 4, "builds": "KVキャッシュ付きの生成（出力が変わらず速くなることを確認）、top-k / top-p サンプリング、勾配累積、FlashAttention の検証", "theory": ["KVキャッシュ：計算の使い回し", "KVキャッシュのメモリとGQA（グループ化クエリAttention）", "top-k・top-p（nucleus）・くり返しペナルティ", "勾配累積：小さなGPUで大きなバッチ", "活性化の再計算（勾配チェックポイント）", "FlashAttention（メモリに優しいAttention）", "分散学習：データ並列・テンソル並列・パイプライン並列・ZeRO"], "python": ["辞書やリストに途中結果をためる", "`time.perf_counter` で速さを測る", "`F.scaled_dot_product_attention`", "`torch.utils.checkpoint`"]}

:::goal
GPTの「仕組み」は前の章で完成しました。この章は「**工学**」の章です。同じGPTを、何倍も速く動かし、少ないメモリで学習させるための技を、実際にコードで確かめていきます。どれも、実際のLLMの開発現場で毎日使われている技です。
:::

:::review-bridge 第3章・第7章・第11章とのつながり
- **第3章（確率と温度・自己回帰生成）**：温度だけで多様性を上げると「ありえない単語」が混ざる問題と、1トークン生成するたびに文章全体を毎回モデルに通し直す「遅さ」の正体を見ました。
- **第7章（自動微分と `.grad`）**：PyTorchでは `backward()` を呼ぶたびに `.grad` が足し算（累積）される性質と、逆伝播のために順伝播の途中結果（活性化）をメモリに保存する仕組みを学びました。
- **第11章（因果Attention $QK^\top$）**：因果マスクにより過去のトークンは未来のトークンを一切見ないこと、そして $T \times T$ のスコア表が文章の長さの2乗で重くなることを確認しました。

この章では、その3つの知識をすべて逆手にとって、**KVキャッシュ・GQA・top-k/top-p・勾配累積・勾配チェックポイント・FlashAttention** という実務の必須工学へとつなげます。
:::

:::minato
仕組みが分かったのに、まだ学ぶことがあるんですか？
:::

:::sensei
車の仕組みが分かっても、F1で勝てるとは限らない。ChatGPTが何億人もの質問に答えられるのは、モデルが賢いからだけじゃない。同じ計算を、いかに速く・安く・たくさんこなすか。その工夫の積み重ねなんだ。今日はピットクルーの修行だよ。
:::

## 準備：キャッシュ対応のGPT

:::tip 実行環境とリソースの目安
- **環境**：CPUで完走できます（GPU不要・外部ダウンロードなし）。
- **メモリと所要時間**：必要RAMは1GB未満、すべての実験を合わせても数秒〜数十秒で終わります。
- **GPUで試す場合**：下のコードは `device=x.device` / `device=idx.device` に対応しているため、`model.to("cuda")` してGPU上で速度差を測ることもできます。
:::

第15章のGPT-2形式のAttentionに、**KVキャッシュ**という仕組みを追加したものを用意します。重みはでたらめでかまいません（速さと正しさを確かめるだけなので）。

:::tip この章のコードは「動かして、結果を見る」でOK
この章のコードは、これまでより密度が高めです。全部の行を理解できなくても大丈夫。まずは貼り付けて実行し、「結果が同じで、速くなった」「勾配が同じ」といった**結果**を確かめましょう。仕組みは「理論の小部屋」で説明します。気になった行があれば、`print(…shape)` を入れて中身をのぞけばOKです。
:::

```python
import math, time
import torch
import torch.nn as nn
import torch.nn.functional as F

class CachedAttention(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.n_head = n_head
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        self.c_proj = nn.Linear(n_embd, n_embd)

    def forward(self, x, cache=None):
        B, T, C = x.shape
        hs = C // self.n_head
        q, k, v = self.c_attn(x).split(C, dim=2)
        q, k, v = [t.view(B, T, self.n_head, hs).transpose(1, 2) for t in (q, k, v)]
        if cache is not None:                      # 過去のKとVを使い回す
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        L = k.shape[2]                             # 過去も含めた長さ
        att = q @ k.transpose(-2, -1) / math.sqrt(hs)
        mask = torch.tril(torch.ones(L, L, device=x.device))[L - T:]    # 新しいT個の行だけのマスク
        att = att.masked_fill(mask == 0, float("-inf"))
        y = F.softmax(att, dim=-1) @ v
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))

class TinyGPT(nn.Module):
    def __init__(self, V=1000, n_embd=256, n_head=4, n_layer=6, block_size=512):
        super().__init__()
        self.wte, self.wpe = nn.Embedding(V, n_embd), nn.Embedding(block_size, n_embd)
        self.ln1 = nn.ModuleList([nn.LayerNorm(n_embd) for _ in range(n_layer)])
        self.attn = nn.ModuleList([CachedAttention(n_embd, n_head) for _ in range(n_layer)])
        self.ln2 = nn.ModuleList([nn.LayerNorm(n_embd) for _ in range(n_layer)])
        self.mlp = nn.ModuleList([nn.Sequential(nn.Linear(n_embd, 4 * n_embd), nn.GELU(), nn.Linear(4 * n_embd, n_embd)) for _ in range(n_layer)])
        self.ln_f, self.head = nn.LayerNorm(n_embd), nn.Linear(n_embd, V)

    def forward(self, idx, caches=None, start_pos=0):
        T = idx.shape[1]
        x = self.wte(idx) + self.wpe(torch.arange(start_pos, start_pos + T, device=idx.device))
        for i in range(len(self.attn)):
            x = x + self.attn[i](self.ln1[i](x), None if caches is None else caches[i])
            x = x + self.mlp[i](self.ln2[i](x))
        return self.head(self.ln_f(x))

torch.manual_seed(0)
model = TinyGPT().eval()
print(f"パラメータ：{sum(p.numel() for p in model.parameters()):,}")
```

```output
パラメータ：5,383,144
```

## ムダに気づく：生成のたびに全部計算し直している

第3章からずっと使ってきた生成ループを思い出してください。

> 文章全体をモデルに通す → 最後の位置の確率で1トークン選ぶ → 付け足す → **また文章全体をモデルに通す** …

100トークン目を生成するとき、1〜99トークン目の計算を、またゼロからやり直しています。でも、因果マスクのおかげで、**過去の位置の計算結果は、未来のトークンが増えても変わりません**（第11章のカンニング検査で確かめましたね）。だったら、前回の計算結果を取っておいて使い回せばいいはずです。

:::theory KVキャッシュ
Attentionで、過去の位置から受け取るのは **Key** と **Value** でした。過去の位置のKeyとValueは、一度計算したら変わりません。そこで、

- 過去のトークンのK・Vを、層ごとに **キャッシュ**（取っておく場所）に保存しておく
- 新しいトークンが来たら、**その1トークンぶんだけ**Q・K・Vを計算し、Kと Vをキャッシュの後ろに付け足す
- 新しいトークンのQで、キャッシュの全K・Vに対してAttentionを計算する

こうすると、1トークンを生成するための計算が「文章全体」から「新しく生まれた1トークンぶん」に減ります。もしキャッシュがないと、$N$ 個のトークンを出すのに毎回 $1 + 2 + \dots + N \approx N^2/2$ トークンぶんの重複計算をしてしまいますが、キャッシュがあれば過去の計算をそのまま再利用できるため、生成が劇的に速くなります。上のコードの `cache` がそれです。これを **KVキャッシュ** と言い、ほぼすべてのLLMの推論で使われています。
:::

キャッシュなし・ありの2通りで生成して、**結果が同じで、速さが違う**ことを確かめましょう。

```python
@torch.no_grad()
def generate_naive(model, idx, n):
    for _ in range(n):
        logits = model(idx)                              # 毎回、全体を計算
        idx = torch.cat([idx, logits[:, -1:].argmax(-1)], dim=1)
    return idx

@torch.no_grad()
def generate_cached(model, idx, n):
    caches = [{} for _ in model.attn]
    logits = model(idx, caches)                          # 最初だけ全体を計算
    pos = idx.shape[1]
    for _ in range(n):
        next_id = logits[:, -1:].argmax(-1)
        idx = torch.cat([idx, next_id], dim=1)
        logits = model(next_id, caches, start_pos=pos)   # 新しい1トークンだけ
        pos += 1
    return idx

prompt = torch.randint(0, 1000, (1, 20))
# time.perf_counter() は「今の時刻（秒）」。前後の差が、かかった時間になる
t0 = time.perf_counter(); a = generate_naive(model, prompt, 200); t1 = time.perf_counter()
b = generate_cached(model, prompt, 200); t2 = time.perf_counter()
print("結果は同じ？", torch.equal(a, b))
print(f"キャッシュなし {t1 - t0:.2f}秒 / キャッシュあり {t2 - t1:.2f}秒 → {(t1 - t0) / (t2 - t1):.1f}倍速い")
```

```output-example
結果は同じ？ True
キャッシュなし 1.93秒 / キャッシュあり 0.31秒 → 6.2倍速い
```

（時間は実行する環境によって変わります。「結果は同じ？ True」が大事です。）文章が長くなるほど、差は大きくなります。

:::scaffold KVキャッシュの形（shape）の成長を追う
`TinyGPT`（4ヘッド・ヘッド次元64）に長さ20のプロンプトを渡し、1トークンずつ生成するときの形を追ってみましょう。

| ステップ | モデルへの入力 `idx` | 新しい `q` の形 | キャッシュ `cache["k"]`, `cache["v"]` の形 | `start_pos` | Attentionスコア `att` |
|---|---|---|---|---|---|
| 最初（Prefill） | `[1, 20]` | `[1, 4, 20, 64]` | `[1, 4, 20, 64]`（新規保存） | `0` | `[1, 4, 20, 20]` |
| 1文字目生成 | `[1, 1]`（新1語のみ） | `[1, 4, 1, 64]` | `[1, 4, 21, 64]`（`dim=2` に連結） | `20` | `[1, 4, 1, 21]` |
| 2文字目生成 | `[1, 1]`（新1語のみ） | `[1, 4, 1, 64]` | `[1, 4, 22, 64]`（さらに +1） | `21` | `[1, 4, 1, 22]` |

- **なぜ過去のQuery（Q）は保存しないのか？**：位置 $t$ の出力は $\text{softmax}(q_t K_{1:t}^\top / \sqrt{d}) V_{1:t}$ で決まるため、過去の $q_1 \dots q_{t-1}$ は二度と使いません。
- **なぜ `start_pos` が必須なのか？**：デコード時は入力が常に長さ1（`T=1`）なので、`start_pos` を渡さないと全トークンに0番目の位置埋め込み `wpe(0)` が足されて出力が壊れてしまいます。
- **Python の3つの小技**：① `cache` は辞書なので、関数の中で `cache["k"] = k` と書き換えると**呼び出し元の `caches[i]` 自体が更新**されます（可変オブジェクト）。② `tril[L - T:]` は、過去も含む $L \times L$ の下三角マスクから**新しい $T$ 個の行（末尾 $T$ 行）だけ**を切り出します（デコード時 $T=1$ なら最終行の `[1, 1, ..., 1]` で全過去を参照）。③ `logits[:, -1:].argmax(-1)` の **`-1:`** は末尾1要素をスライスで選ぶことで形 `[B, 1, V]` を維持し、`argmax(-1)` の返り値を **`[B, 1]`** に保ってそのまま `torch.cat([idx, next_id], dim=1)` できるようにしています。
:::

:::exercise ch16-q01 ch16-q02 ch16-q03
:::

## KVキャッシュのメモリと、GQA

キャッシュは速さと引き換えに **メモリ** を使います。どれくらい使うのか、計算してみましょう。

```python
def kv_cache_bytes(n_layer, n_kv_head, head_dim, n_tokens, bytes_per_num=2):
    return 2 * n_layer * n_kv_head * head_dim * n_tokens * bytes_per_num   # 2 = KとV

# Qwen2.5-0.5B：24層、Queryのヘッド14、K・Vのヘッド2、ヘッドの大きさ64
per_token = kv_cache_bytes(24, 2, 64, 1)
print(f"1トークンあたり {per_token / 1024:.0f} KB → 32,768トークンで {kv_cache_bytes(24, 2, 64, 32768) / 1e9:.2f} GB")
print(f"もしK・Vのヘッドも14個なら → 32,768トークンで {kv_cache_bytes(24, 14, 64, 32768) / 1e9:.2f} GB")
```

```output
1トークンあたり 12 KB → 32,768トークンで 0.40 GB
もしK・Vのヘッドも14個なら → 32,768トークンで 2.82 GB
```

:::theory GQA：Key・Valueのヘッドを共有する
Qwen2.5-0.5Bは、Queryのヘッドが14個あるのに、KeyとValueのヘッドは**2個だけ**です。7個のQueryヘッドが、1組のKey・Valueを**共有**しているのです。これを **GQA**（Grouped-Query Attention、グループ化クエリAttention）と言います。

性能はほとんど落ちずに、KVキャッシュのメモリが7分の1になります（上の計算では2.82GB → 0.40GB）。長い文章を扱うLLMや、たくさんの人が同時に使うサービスでは、KVキャッシュのメモリが一番の悩みの種なので、最近のLLMのほとんどがGQAを採用しています。K・Vのヘッドを1組だけにした極端な版は **MQA**（Multi-Query Attention）と呼ばれます。
:::

:::scaffold 数式の解剖：なぜKVキャッシュは $2 \times L \times H_{kv} \times d \times T \times b$ になるのか？
キャッシュに保存するテンソルは、全 $L$ 層それぞれに「Key用とValue用の **2つ**」、形 `[H_kv, T, d]`、1数値あたり $b$ バイト（fp16なら $b=2$）です。したがって、

$$\text{KVキャッシュ（バイト）} = \underbrace{2}_{\text{KとV}} \times \underbrace{L}_{\text{層数}} \times \underbrace{H_{kv}}_{\text{KVヘッド数}} \times \underbrace{d}_{\text{ヘッド次元}} \times \underbrace{T}_{\text{トークン数}} \times \underbrace{b}_{\text{バイト数}}$$

| 方式 | Queryヘッド数 $H_q$ | KVヘッド数 $H_{kv}$ | KVキャッシュの大きさ | 特徴 |
|---|---|---|---|---|
| **MHA**（従来型） | 14 | 14 | 大きい（基準 1倍） | 品質は高いが長文でVRAMを圧迫 |
| **GQA**（現代の標準） | 14 | 2（7個ずつ共有） | **1/7 に削減！** | 品質をほぼ保ちつつ大幅省メモリ |
| **MQA**（極端版） | 14 | 1（全部で共有） | 1/14（最小） | 最省メモリだがやや品質低下することも |
:::

:::exercise ch16-q04 ch16-q05
:::

## 賢いサイコロ：top-k と top-p

第3章では、温度でサイコロの尖り具合を調整しました。でも、温度を上げると「ありえない候補」まで選ばれてしまう問題がありました（温度1.5の支離滅裂な文章を思い出してください）。そこで、**候補をあらかじめ絞ってから**サイコロを振る方法が使われます。

```python
words = ["猫", "犬", "人間", "名前", "机", "宇宙", "の"]
logits = torch.tensor([3.0, 1.6, 1.2, 0.4, -1.0, -1.5, -2.0])
probs = F.softmax(logits, dim=0)

def top_k_filter(probs, k):
    keep = torch.zeros_like(probs)
    idx = torch.topk(probs, k).indices
    keep[idx] = probs[idx]
    return keep / keep.sum()

def top_p_filter(probs, p):
    sorted_p, order = torch.sort(probs, descending=True)
    cum = torch.cumsum(sorted_p, dim=0)
    n_keep = int((cum < p).sum()) + 1            # 累積がpを超えるまでの最小の候補数
    keep = torch.zeros_like(probs)
    keep[order[:n_keep]] = probs[order[:n_keep]]
    return keep / keep.sum()

show = lambda p: "  ".join(f"{w}{x:.2f}" for w, x in zip(words, p) if x > 0)
print("そのまま ：", show(probs))
print("top-k=3 ：", show(top_k_filter(probs, 3)))
print("top-p=0.9：", show(top_p_filter(probs, 0.9)))
```

```output
そのまま ： 猫0.66  犬0.16  人間0.11  名前0.05  机0.01  宇宙0.01  の0.00
top-k=3 ： 猫0.71  犬0.17  人間0.12
top-p=0.9： 猫0.71  犬0.17  人間0.12
```

:::theory top-k と top-p（nucleus sampling）
- **top-k**：確率の高い上位 **k個** だけを機械的に候補に残す方法です。「テストの成績上位k人を常に合格にする」定員固定の選抜のようなものです。シンプルですが、1位の候補が確率99%で確定している場面でも無理やりk個の候補を残してしまい、たまに事故が起きます。
- **top-p**（nucleus sampling、核サンプリング）：確率の高い順に足していき、合計が **p**（例えば0.9＝90%）を超えるまでの候補だけを残す方法です。「上位から足して得点全体の9割を占めるグループを選ぶ」方式です。モデルが答えに自信満々なときは1〜2個でスッと打ち切られ、迷っているときは自然に多くの候補が残るため、状況に応じて賢く柔軟に絞り込めます。

どちらも、残した候補の確率を足して1になるように割り直してから、サイコロを振ります。実際のチャットでは、「温度0.7、top-p 0.8」のような組み合わせがよく使われます。

もう1つ、同じ言葉をくり返しすぎるのを防ぐ **くり返しペナルティ**（repetition penalty）もよく使われます。すでに出てきたトークンの点数を少し下げる、という単純な方法です。第3章で小さなモデルが同じフレーズをくり返したのを、これで和らげられます。
:::

:::scaffold 5語の手計算で完全理解：`top-k=2` と `top-p=0.85` と再正規化
5つの単語の確率が `["猫": 0.50, "犬": 0.30, "鳥": 0.10, "机": 0.05, "月": 0.05]` だったとします。

| 順位 | 単語 | 元の確率 | 累積確率 | `top-k = 2`（上位2個） | `top-p = 0.85`（累積が0.85以上になる最小個数） |
|---|---|---|---|---|---|
| 1 | 猫 | `0.50` | `0.50` | 残す → $0.50 / 0.80 = \mathbf{0.625}$ | 残す → $0.50 / 0.90 = \mathbf{0.556}$ |
| 2 | 犬 | `0.30` | `0.80`（まだ0.85未満！） | 残す → $0.30 / 0.80 = \mathbf{0.375}$ | 残す → $0.30 / 0.90 = \mathbf{0.333}$ |
| 3 | 鳥 | `0.10` | **`0.90`**（ここで0.85超え！） | 0 | 残す → $0.10 / 0.90 = \mathbf{0.111}$ |
| 4 | 机 | `0.05` | `0.95` | 0 | 0 |
| 5 | 月 | `0.05` | `1.00` | 0 | 0 |

ポイントは2つです。① `top-p = 0.85` では2語目の累積が `0.80 < 0.85` なので**3語目まで含めて3個残る**こと、② 切り落とした後に残った合計（`0.80` や `0.90`）で割り直す（**再正規化**）ことで、確率の合計を `1.0` に戻すことです。コードの `n_keep = int((cum < p).sum()) + 1` は「累積が `p` にまだ届いていない個数（`0.50` と `0.80` の2個）に、`p` をちょうど超える1個を足す（`2 + 1 = 3`）」という書き方で、`order` は元の単語番号への対応表なので、`keep[order[:n_keep]] = ...` で並べ替え前の正しい位置へ確率を書き戻しています。
:::

:::widget softmax full
:::

上のデモは、第3章のサイコロに top-k と top-p のつまみを付けたものです。温度を上げて候補を平らにしてから、top-p を0.8くらいに下げてみましょう。「机」のようなありえない候補が、サイコロから消えるのが分かります。`transformers` では、次のように指定するだけで使えます（Qwenなどで試すときに）。

```python no-run
out = model.generate(**inputs, max_new_tokens=100, do_sample=True,
                     temperature=0.7, top_p=0.8, top_k=50, repetition_penalty=1.1)
```

:::exercise ch16-q06 ch16-q07 ch16-q08 ch16-q09
:::

## 学習の工学1：勾配累積

T4のメモリに、バッチ64が入らない。でもバッチ64で学習したい。そんなときの技が **勾配累積**（gradient accumulation）です。小さなバッチで何回か `backward()` して勾配を**ためて**から、まとめて1回更新します。第7章で「`.grad` は足し算されていく」と注意しましたが、それを逆に利用するのです。

```python
torch.manual_seed(0)
net = nn.Linear(16, 4)
x, y = torch.randn(32, 16), torch.randint(0, 4, (32,))

net.zero_grad()
F.cross_entropy(net(x), y).backward()            # バッチ32で1回
g_big = net.weight.grad.clone()

net.zero_grad()
for i in range(4):                               # バッチ8を4回に分ける
    xb, yb = x[i * 8:(i + 1) * 8], y[i * 8:(i + 1) * 8]
    (F.cross_entropy(net(xb), yb) / 4).backward()    # 4で割ってから足し込む
g_acc = net.weight.grad

print("勾配は同じ？", torch.allclose(g_big, g_acc, atol=1e-6))
```

```output
勾配は同じ？ True
```

メモリに乗るのは「バッチ8」ぶんだけなのに、バッチ32で計算したのと同じ勾配が手に入りました。計算の量はバッチ32を1回やるのと同じなので、時間は大きくは変わりません（小分けにするぶん、少し遅くなる程度）。減るのは**途中の計算結果（活性化）のメモリ**で、だいたい4分の1になります。モデルの重み・勾配・AdamWの記録（第15章の「1パラメータあたり16バイト」）は、バッチの大きさに関係なく必要なので減りません。損失を累積回数（4）で割るのを忘れないのがコツです。

:::scaffold なぜ「損失 ÷ `accum_steps`」が必須なのか？4サンプルで確かめる
`F.cross_entropy` はバッチ内の**平均**を返します。4サンプルの損失 $\ell_1, \ell_2, \ell_3, \ell_4$ を「バッチ4一括」と「バッチ2 × 2回累積」で比べてみましょう。

$$\text{バッチ4一括の平均} = \frac{\ell_1 + \ell_2 + \ell_3 + \ell_4}{4} = \frac{1}{2}\left(\frac{\ell_1 + \ell_2}{2}\right) + \frac{1}{2}\left(\frac{\ell_3 + \ell_4}{2}\right)$$

それぞれのミニバッチ平均を `accum_steps`（ここでは `2`）で割ってから足し込むと、一括平均と**数学的に完全一致**します。もし割り忘れると勾配が `accum_steps` 倍に膨らみ、学習率を勝手に何倍にもしたのと同じになってしまいます。また、`opt.step()` と `opt.zero_grad()` は「`accum_steps` 回たまった後に1回だけ」呼びます。
:::

:::exercise ch16-q10 ch16-q11
:::

## 学習の工学2：活性化の再計算

学習中のメモリを一番食うのは、パラメータではなく、**逆伝播のために取っておく途中の計算結果**（活性化）であることがよくあります。第7章の計算グラフを思い出してください。`backward()` のために、順方向の途中の値を全部覚えておく必要がありました。

:::theory 勾配チェックポイント
**勾配チェックポイント**（activation checkpointing）は、途中の値を**覚えておかずに捨ててしまい**、逆伝播で必要になったときに**もう一度計算し直す**方法です。計算時間が約3割増える代わりに、メモリを大幅に節約できます。「メモを取らずに、必要なときに考え直す」作戦です。PyTorchでは `torch.utils.checkpoint.checkpoint(block, x)` のように、ブロックを包むだけで使えます。
:::

```python
from torch.utils.checkpoint import checkpoint

block = nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Linear(256, 64))
x = torch.randn(8, 64, requires_grad=True)
out1 = block(x).sum(); out1.backward(); g1 = x.grad.clone()
x.grad = None
out2 = checkpoint(block, x, use_reentrant=False).sum(); out2.backward(); g2 = x.grad
print("同じ勾配？", torch.allclose(g1, g2))
```

```output
同じ勾配？ True
```

:::scaffold 活性化の再計算：何を捨てて、何を残すのか？
Transformerの24層すべての中間計算（LayerNorm後・Q/K/V・Attentionスコア・MLPの4倍幅の中間層など）をVRAMに残すと、長文では重み本体より何倍もメモリを食います。

| 方式 | 順伝播でVRAMに保存するもの | 逆伝播の動き | 計算時間 | 勾配の精度 |
|---|---|---|---|---|
| 通常学習 | 全ブロック内部の中間値すべて | 保存した値をそのまま読む | 基準（1.0倍） | 正確 |
| **勾配チェックポイント** | **各ブロックの入口 `x` だけ** | 必要な瞬間にそのブロックだけ再計算 | 約1.3倍（+3割） | **数学的に完全一致** |

推論時（`torch.no_grad()`）はそもそも逆伝播をしないため、勾配チェックポイントは**学習専用の省メモリ技**です。なお、PyTorch 2系では **`use_reentrant=False`** を付けるのが安全・推奨の指定です（古い既定方式の微妙な勾配バグを避けるため）。また、少し下の `q, k, v = (torch.randn(...) for _ in range(3))` は、同じ形のランダムテンソルを3つ作って一括で代入するPythonの短縮記法です。
:::

:::exercise ch16-q12
:::

## 学習の工学3：FlashAttention

Attentionは、文章の長さ $T$ に対して $T \times T$ の点数表を作ります。長さ8000なら6400万マス。これをGPUのメモリに書いて、また読んで……をくり返すのが遅さの原因でした。

**FlashAttention** は、点数表を**小さなタイルに分けて**、GPUの中の超高速な小さいメモリの中だけで計算を済ませてしまう方法です。結果は同じなのに、速く、メモリも少なく済みます。PyTorchでは `F.scaled_dot_product_attention` を使うと、使える環境なら自動でFlashAttention（などの高速な方法）が選ばれます。

```python
torch.manual_seed(0)
q, k, v = (torch.randn(2, 4, 128, 32) for _ in range(3))     # [B, ヘッド, T, hs]

att = q @ k.transpose(-2, -1) / math.sqrt(32)
att = att.masked_fill(torch.tril(torch.ones(128, 128)) == 0, float("-inf"))
manual = F.softmax(att, dim=-1) @ v

fast = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print("手作りと同じ？", torch.allclose(manual, fast, atol=1e-5))
```

```output
手作りと同じ？ True
```

第15章の `CausalSelfAttention` の中の4行（点数→マスク→softmax→Vを掛ける）を、この1行に置き換えるだけで、GPUでは何倍も速くなります。自分のGPTを速くしたくなったら、最初に試すべき改造です。

:::scaffold GPUのメモリ階層（SRAM vs HBM）：FlashAttentionが「近似なし」で速く省メモリな理由
GPUの内部には、性格のまったく違う2種類のメモリがあります。

| メモリ | 例え | 容量の目安 | 読み書きの速さ |
|---|---|---|---|
| **HBM**（メインVRAM） | 広い書庫 | 数十GB（T4は約15GB） | 比較的遅い（ここへの往復がボトルネック！） |
| **SRAM**（チップ内キャッシュ） | 机の上 | 数十MB（ごく小さい） | **HBMの10倍以上 超高速！** |

- **標準Attention**：巨大な $T \times T$ 行列（$O(T^2)$）を丸ごとHBMに書き出し → マスクのためにまたHBMから読んで書き出し → softmaxのためにまた読み書き……と、遅い書庫を何度も往復します。
- **FlashAttention**：$Q, K, V$ を小さなタイルに分けて机の上（SRAM）へ運び、オンラインsoftmaxという工夫で**巨大な $T \times T$ 行列を一度もHBMに書き出さずに**正確な出力だけを計算します。その結果、HBMの消費は $O(T^2) \to O(T)$ に激減し、速度も数倍に跳ね上がります。
:::

:::deep torch.compile
`model = torch.compile(model)` の1行で、PyTorchがモデルの計算をまとめて最適化してくれます（初回の実行は準備に時間がかかります）。GPU上では、学習が数割速くなることがよくあります。
:::

:::exercise ch16-q13
:::

## 何百枚ものGPUで学習する：分散学習

1枚のGPUに乗らない、あるいは1枚では何年もかかる学習は、たくさんのGPUで分担します。この教科書の範囲（無料の環境）ではめったに使いませんが、論文やニュースを読むために、考え方だけは押さえておきましょう。

:::theory 分散学習の4つの作戦
- **データ並列**（DDP）：GPUごとにモデルを**丸ごとコピー**し、違うデータで学習。勾配だけを全GPUで平均する。一番シンプルで、よく使われる。でも、モデルが1枚に乗らないと使えない
- **ZeRO / FSDP**：データ並列の発展版。パラメータ・勾配・Adamの記録（第15章の16バイトの内訳）を、GPUたちで**分割して持ち合う**。必要なときだけ集めてくる。1枚に乗らない大きさのモデルも学習できる
- **テンソル並列**：1つの行列の掛け算を、**行列を分割して**複数のGPUで計算する。1つの層が大きすぎるときに使う。GPU間の通信が多いので、同じマシン内のGPUどうしで使う
- **パイプライン並列**：層ごとに担当のGPUを決める（1〜10層はGPU1、11〜20層はGPU2…）。工場の流れ作業。待ち時間（バブル）を減らす工夫が必要

最先端のLLMは、これらを全部組み合わせて（「3D並列」などと呼ばれます）、数千〜数万枚のGPUで学習されています。
:::

:::free 0円で分散学習を体験するなら
Kaggleのノートブックでは、無料で「T4×2」（GPU2枚）を選べることがあります。PyTorchの `torchrun` と DDP を使えば、2枚でのデータ並列を体験できます。興味がある人は、PyTorch公式の「DDPチュートリアル」を、Kaggleで試してみてください（[付録A](a-setup.html)にKaggleの使い方があります）。
:::

:::minato
分散学習や FlashAttention、名前はよく聞きますが、論文の数式まで出てくると急に難しく見えそうで……。
:::

:::sensei
大丈夫！ どれも「メモリに載らない・読み書きが遅い」を工夫で解決しているだけなんだ。2ブロックの小さな数字で手計算しながら確認しよう。
:::

:::paper FlashAttention のオンライン softmax・Prefill vs Decode・GQA `repeat_kv`
論文や推論高速化の技術記事で頻出する3つの仕組みを、数式と最小の手計算でつなげておきます。

**① オンライン safe softmax（2ブロック手計算）**
FlashAttention が巨大な $T \times T$ 表を作らずに正確な softmax を計算できる秘密が、最大値 $m$ と分母の合計 $\ell$ を少しずつ更新する次の公式です。スコア列 `[2, 4 | 6, 3]` を2ブロックに分けて追ってみましょう（第3章の max引き算の応用です！）。
- **ブロック1 `[2, 4]`**：$m_1 = 4$、$\ell_1 = e^{2-4} + e^{4-4} = e^{-2} + 1 \approx 1.135$
- **ブロック2 `[6, 3]`**：ブロック内最大値 $m_2 = 6$、$\ell_2 = e^{6-6} + e^{3-6} = 1 + e^{-3} \approx 1.050$
- **合体（ここが魔法！）**：新しい最大値 $m_{\text{new}} = \max(m_1, m_2) = 6$。古い $\ell_1$ に補正係数 $e^{m_1 - m_{\text{new}}} = e^{4 - 6} = e^{-2}$ を掛けるだけで、**過去のスコアを見直さずに**正しい分母が手に入ります！
  $$\ell_{\text{new}} = e^{m_1 - m_{\text{new}}} \ell_1 + e^{m_2 - m_{\text{new}}} \ell_2 = e^{-2}(1.135) + 1 \cdot 1.050 \approx 1.204$$
  （※ 直接計算 $e^{-4} + e^{-2} + e^0 + e^{-3} \approx 0.018 + 0.135 + 1.0 + 0.050 = 1.203$ と完全一致！ 分子 $O$ も同じ係数でスケール更新します。第27章ではこれを純Pythonで動かします。）

**② Prefill と Decode のボトルネックの違い**

| フェーズ | 何をするか | 律速（ボトルネック） | 代表的な速度指標 |
|---|---|---|---|
| **Prefill**（入力処理） | プロンプト全 $T$ トークンを並列に処理し KV キャッシュを作る | **計算律速**（compute-bound：行列積が大きい） | **TTFT**（Time To First Token：最初の1文字が出るまで） |
| **Decode**（逐次生成） | 1トークンずつ `w @ v` を回し KV キャッシュを読む | **メモリ帯域律速**（memory-bandwidth-bound：毎回巨大重みをHBMから読む） | **TPOT**（Time Per Output Token：1文字あたりの待ち時間） |

**③ GQA の `repeat_kv`**：公式コード（Llama / Qwen 等）では、2個しかない K/V ヘッドを 14 個の Q ヘッドと掛け算する前に `repeat_kv(k, n_rep=7)`（`.expand` と `.reshape` で 7 回コピーして `[B, 14, T, d]` に見せる処理）を呼びます。
:::

:::paper ZeRO Stages 1–3 のメモリ式と nucleus sampling の集合記法
- **ZeRO（Rajbhandari et al., 2020）のメモリ削減式**：1パラメータあたりの合計メモリは、混合精度重み（fp16: $2\Psi$）・勾配（fp16: $2\Psi$）・オプティマイザ状態（fp32控え重み＋AdamWの $m, v$: $12\Psi$）で合計 **$16\Psi$ バイト**（第15章！ $\Psi$ はパラメータ数、$N_d$ はGPU枚数）。何を $N_d$ 枚で分割するかで3段階に分かれます。

| 段階 | GPU間で分割するもの | 1GPUあたりのメモリ（重み・勾配・状態） |
|---|---|---|
| **DP（通常DDP）** | なし（全部を全GPUに複製） | $2\Psi + 2\Psi + 12\Psi = 16\Psi$ |
| **ZeRO-1** | オプティマイザ状態（$12\Psi$）のみ | $4\Psi + \dfrac{12\Psi}{N_d}$ |
| **ZeRO-2** | ＋勾配（$2\Psi$） | $2\Psi + \dfrac{14\Psi}{N_d}$ |
| **ZeRO-3 / FSDP** | ＋パラメータ重み（$2\Psi$）も全部 | $\dfrac{16\Psi}{N_d}$ |

- **top-p（nucleus sampling）の論文表記**：確率を高い順に足したとき合計が $p$ 以上になる**最小のトークン集合**を $V^{(p)}$ と書きます。
  $$\sum_{x \in V^{(p)}} P(x \mid x_{<t}) \ge p$$
  集合に含まれないトークンを 0 にし、残りを $p' = \sum_{x \in V^{(p)}} P(x \mid x_{<t})$ で割り直して再正規化します。
:::

:::warn よくあるつまずき
- **KVキャッシュ付きの生成で結果が変わる**：位置の埋め込みの番号（`start_pos`）がずれていないか確認しましょう。キャッシュを使うときは、新しいトークンの位置は「これまでの長さ」から始まります。
- **勾配累積で学習がおかしい**：損失を累積回数で割っていないと、学習率が実質何倍にもなってしまいます。また、`zero_grad()` は「更新した後」に1回だけ呼びます。
- **`scaled_dot_product_attention` が遅い・使えない**：古いGPUや古いPyTorchでは、FlashAttentionが選ばれないことがあります。それでも結果は正しいので、心配はいりません。
:::

:::exercise ch16-q14
:::

:::checklist
- KVキャッシュあり・なしで、同じ結果がより速く出ることを確かめた
- KVキャッシュのメモリを計算し、GQAで減る理由を説明できる
- top-k と top-p の違いを説明できる
- 勾配累積で、大きなバッチと同じ勾配になることを確かめた
- `scaled_dot_product_attention` が手作りのAttentionと一致することを確かめた
- 分散学習の4つの作戦を、ひとことずつ説明できる
:::

:::recap
- **KVキャッシュ**：過去のKey・Valueを取っておき、新しいトークンだけ計算する。生成が大幅に速くなる
- KVキャッシュのメモリ ＝ 2 × 層数 × K/Vのヘッド数 × ヘッドの大きさ × トークン数 × バイト数。**GQA**で減らせる
- **top-k / top-p** で候補を絞ってからサンプリングする。くり返しペナルティも
- **勾配累積**・**勾配チェックポイント**・**FlashAttention**・混合精度で、少ないメモリで速く学習する
- 大きなLLMは、データ並列・ZeRO・テンソル並列・パイプライン並列を組み合わせて学習する
:::

:::sensei
第4部、お疲れさま！ ここまでで、キミは「LLMを中身から作れる人」になった。次の第5部からは、視点を変える。世界中の企業が何億円もかけて事前学習したモデルを**借りてきて**、キミの目的に合わせて鍛え直す。現代のLLM開発の、いちばん実践的な部分だ。
:::
