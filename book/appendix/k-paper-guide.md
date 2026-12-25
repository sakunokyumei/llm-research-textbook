{"title": "論文読解ハンドブック", "short": "論文読解ハンドブック", "subtitle": "数式記号・英語略語・実験表・公式コードをすぐ引ける逆引きガイド"}

arXiv の英語論文を開いたときに、隣のタブで開いておくための**逆引きシート**です。手を動かしながら1本丸ごと解剖する手順は[第27章 原論文を丸ごと解剖する](27-paper-reading.html)にあります。

:::sensei
論文を読むときに、記号や略語を丸暗記する必要はない。分からない記号に出会ったらこのページで引いて、「Python で書くと何行目か？」に直そう。それだけで英語PDFはただの設計図になる！
:::

## 1. 数式記号の逆引き表

| 論文の記号 | 読み方・意味 | Python / PyTorch での翻訳 | 詳しく出る章 |
|---|---|---|---|
| $X \in \mathbb{R}^{B \times T \times d}$ | 実数が並ぶ3次元テンソル（形 $B \times T \times d$） | `X.shape == (B, T, d)`（`float`） | 第6・27章 |
| $\mathbb{E}_{x \sim \mathcal{D}}[f(x)]$ | データ分布 $\mathcal{D}$ 上の期待値（平均） | `sum(f(x) for x in data) / len(data)` | 第5・27章 |
| $\arg\max_i f(i)$ / $\arg\min_i f(i)$ | 最大／最小値そのものではなく**その番号（位置）** | `max(range(n), key=lambda i: f(i))` | 第3・7・27章 |
| $\|x\|_2$ | L2ノルム（ベクトルの長さ） | `torch.linalg.vector_norm(x)` | 第8・10章 |
| $\|W\|_F$ | フロベニウスノルム（全要素2乗和の平方根） | `math.sqrt(sum(v*v for r in W for v in r))` | 第19・27章 |
| $A \odot B$ | アダマール積（要素ごとの掛け算） | `A * B`（行列積 `A @ B` と区別！） | 第6・10・27章 |
| $\mathbb{I}[\text{条件}]$ | 指示関数（真なら `1`、偽なら `0`） | `1 if cond else 0` | 第20・27章 |
| $O(T^2 d)$ | 計算量のオーダー（Big-O記法） | $T$ が2倍なら約4倍になる目安 | 第11・16・27章 |
| $e^{im\theta}$ | オイラーの公式（$\cos m\theta + i\sin m\theta$） | 2次元回転（RoPE） | 第25章 |
| $\hat{y}$ / $\tilde{x}$ | 予測値・推定値（ハット）／変形後（チルダ） | `y_hat` / `x_tilde` | 第4・10・22章 |
| $\cancel{a}$ | 約分や相殺で消える項（キャンセル） | 式の上で上下またはプラスマイナスで消す | 第22章 |
| $x_{<t}$ | 位置 $t$ より**前**のトークン列全部 | `x[:t]` | 第3・5章 |
| $\nabla_\theta \mathcal{L}$ | パラメータ $\theta$ についての損失の勾配 | `loss.backward()` 後の `p.grad` | 第7・22章 |
| $A \sim \mathcal{N}(0, \sigma^2)$ | 平均 $0$・分散 $\sigma^2$ の正規分布からサンプリング | `torch.randn(...) * sigma` | 第10・19章 |
| $\log$ / $\ln$ | LLM論文ではほぼ常に**自然対数**（底 $e$） | `math.log(x)`（2進対数は $\log_2$ と明記） | 第5・14章 |

:::tip 記号に詰まったら「$N=2, T=3$」を代入する
添字が $i, j, t, k$ と並んで頭が止まったら、すべての長さを `2` か `3` にして小さなリストに書き下しましょう（[第27章](27-paper-reading.html)のセルのように実行すれば確実に検算できます）。
:::

## 2. 列ベクトル流儀と PyTorch 行ベクトル流儀の変換

論文の数式と PyTorch コードで最もよく起きるズレが、**「入力 $x$ を縦に並べるか、横に並べるか」**です。

| 項目 | 多くの論文（列ベクトル流儀） | PyTorch / LLM 実装（行・バッチ流儀） |
|---|---|---|
| 1件の入力 $x$ の形 | 縦ベクトル $[d_{\text{in}}, 1]$ | 横にバッチ化 $[B, T, d_{\text{in}}]$ |
| 全結合層の式 | $y = W x + b$ | `y = x @ W.T + b`（`nn.Linear` 内部） |
| 重み `W` の形 | $[d_{\text{out}}, d_{\text{in}}]$ | `nn.Linear.weight.shape == [d_out, d_in]` |
| 出力の形 | $[d_{\text{out}}, 1]$ | $[B, T, d_{\text{out}}]$ |
| 転置が起きる理由 | 左から $W$ を掛ける | 右から $W^\top$ を掛ける（$(Wx)^\top = x^\top W^\top$） |

:::warn GPT-2 の `Conv1D` だけ向きが逆！
第15章で見たとおり、Hugging Face の古い GPT-2 実装（`Conv1D`）は重みを `[in, out]` で保存しているため、`state_dict` をコピーするときに `.t()`（転置）が必要になります。新しい Llama / Qwen 系（`nn.Linear`）は `[out, in]` で統一されています。
:::

## 3. 英語論文の定型略語（早見表）

| 略語 | 元の英語 | 日本語での読み方・例 |
|---|---|---|
| `w.r.t.` | with respect to | 〜に関して（differentiate w.r.t. $\theta$） |
| `i.i.d.` | independent and identically distributed | 独立同分布（互いに独立で同じ分布から抽出） |
| `s.t.` | such that | 〜を満たすように（条件の指定） |
| `w/o` | without | 〜なしで（`w/o RoPE` ＝ RoPEなし） |
| `w/` | with | 〜ありで |
| `cf.` | confer | 〜を参照せよ・比較せよ |
| `e.g.` | exempli gratia | たとえば（for example） |
| `i.e.` | id est | すなわち（言い換え・in other words） |
| `resp.` | respectively | それぞれ順に（A and B are 1 and 2, resp.） |
| `SOTA` | state of the art | その時点での最高性能 |
| `et al.` | et alia | 〜ら（著者3人以上の省略） |
| `a.k.a.` | also known as | 別名・〜としても知られる |
| `Eq.` / `Fig.` / `Tab.` | Equation / Figure / Table | 式 / 図 / 表 |
| `Sec.` / `App.` | Section / Appendix | 節 / 付録（詳細証明や実験条件がよくある） |

## 4. ベンチマーク・評価指標・アブレーション表の読み方

### 表の記号と監査チェック

| 記号・表現 | 意味 | 監査で見るポイント |
|---|---|---|
| `↑`（higher is better） | 大きいほど良い | 正答率・`pass@k`・nDCG・勝率 |
| `↓`（lower is better） | 小さいほど良い | 損失・PPL・BPB・誤差率・TTFT/TPOT |
| `±` | 標準誤差・標準偏差 | 差が `±` の幅より本当に大きいか？ |
| `w/o ○○` | 部品 ○○ を外した実験 | アブレーション。その部品の効果を裏付ける |
| **太字** / 下線 | 列内の1位 / 2位 | **条件が同じか**（総パラメータ・データ量・学習ステップ）を必ず確認 |
| `Active` vs `Total Params` | 推論で使う数 vs 全保持数 | MoEではVRAMは `Total` 基準で決まる |

### よく出る評価指標・ベンチマーク

| 名前 | 何を測るか | 単位・注意点 |
|---|---|---|
| **PPL**（Perplexity） | 言語モデルの予測の迷い具合（`↓`） | トークナイザーや評価文が違うと比較不可 |
| **BPB**（Bits Per Byte） | 1バイトあたりの予測情報量（`↓`） | 異なる語彙・BPE同士を公平に比較できる |
| **`pass@k`** | `k` 回生成して1回以上テスト通過する確率（`↑`） | HumanEval / MBPP 等のコード評価 |
| **Elo** | 相対的な強さレート（`↑`） | 差 `+400` で予想勝率約 `90.9%`（Chatbot Arena） |
| **`Recall@k` / `Hit@k`** | 検索上位 `k` 件に正解がどれだけ入ったか（`↑`） | RAG検索側の評価 |
| **`MRR` / `nDCG@k`** | 正解の**順位の高さ**も評価（`↑`） | 1位に出るほど高得点 |
| **MMLU / MMLU-Pro** | 大学〜専門レベルの多分野知識 | 4択/10択正答率 |
| **GSM8K / MATH** | 算数〜競技数学の計算・推論 | 最終数値一致（CoTを多用） |
| **GPQA（Diamond）** | 博士レベルの科学選択問題 | 専門外の検索なし正答が難しい |
| **HumanEval / MBPP** | Python関数の自動テスト通過 | `pass@1` が定番 |
| **IFEval** | 文字数・JSON形式などの指示遵守 | ルールによる自動判定 |
| **MT-Bench / Arena-Hard** | 自由回答の対話品質 | LLM-as-a-judge / 勝率 |

## 5. 公式リポジトリ（GitHub）を読むチェックリスト

論文のコードを `git clone` したら（コマンドは[付録C](c-terminal.html)）、次の順に開くと迷いません。

1. **`README.md` と `requirements.txt`**：再現に必要なライブラリ・GPU目安・実行コマンドを見る
2. **`config.json` / `config.py`**：`hidden_size`、`num_hidden_layers`、`num_attention_heads`、`num_key_value_heads`、`intermediate_size`、`vocab_size`、`max_position_embeddings` を確認し、第12・15章の変数に対応づける
3. **モデル本体（`model.py` / `modeling_llama.py` 等）**：`forward` だけを上から追う。特に確認する4か所：
   - QKV射影（`c_attn` か `q_proj/k_proj/v_proj` か）
   - 位置エンコード（学習 `wpe` か `rotate_half` RoPE か）
   - GQA の複製（`repeat_kv`）
   - FFN（GELU MLP か SwiGLU の `gate_proj/up_proj/down_proj` か）
4. **テンソル表記の違いを翻訳**：`torch.einsum("bhtd,bhsd->bhts", q, k)` は `q @ k.transpose(-2, -1)` と同じ（[付録B](b-python.html)）。
5. **学習スクリプト（`train.py`）**：損失関数・マスク（`-100`）・`weight_decay` の1D除外・`bf16/fp16`・`argparse` 引数を確認する
6. **最小サイズで形状確認**：本物の重みは落とさず、小さな設定（`hidden_size=32, num_hidden_layers=2` など）で1バッチの `shape` と損失値を流して確かめる

## 6. 論文を解剖するためのAI質問テンプレート

生成AIに要約を丸投げせず、**「主張と証拠を突き合わせる」「小さな例で検算する」**ように聞くと、研究力が伸びます。

### Method の数式・`Algorithm 1` をPythonに落とすとき

```text
次の論文の式（または Algorithm 1）を、数学が苦手で Python 基礎構文レベルの読者向けに分解してください。
1. 各記号の意味とテンソル形（shape）の表を作る
2. 小さな具体例（N=2〜3、または4要素）で手計算のトレースを示す
3. Python 標準ライブラリ（または最小の PyTorch）だけで動く検算コードを書く
4. 各項を「もし消したら何が起きるか」で説明する

【論文の式・Algorithm】
（ここに該当箇所を貼る）
```

### 主張と実験表のズレを監査するとき

```text
この論文の Abstract の主張と、Experiments 表の数値を突き合わせて批判的に監査してください。
次の4点を必ず確認し、表に書いていないことは「記載なし（判断不可）」と明記してください。
1. 比較対象（ベースライン）とパラメータ数（Active / Total）・学習トークン数は公平か？
2. 指標の向き（↑/↓）と太字・誤差幅（±）は主張を裏付けているか？
3. アブレーション（w/o）で、提案手法の各部品の寄与が切り分けられているか？
4. Limitations や失敗条件として見落とされている点はないか？

【Abstract の主張】
（貼る）

【実験表の数値】
（貼る）
```

:::warn AIの要約も必ず原論文で照合する
AIは論文にない数値や条件をもっともらしく補ってしまうことがあります（第21章のハルシネーション）。**表の数字・式中の符号・条件（`Active` vs `Total`、データ量、温度）は必ずPDF原文と突き合わせてください。**
:::
