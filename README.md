# 『Holo_Koinonia』EVO8 推奨 LM Studio モデルロード設定ガイド

本ドキュメントは、ローカルLLMとの音声・テキストインターフェース、『Holo_Koinonia』（略称・ホロコイ）・EVO8において、`Gemma 4 26B (MoE / Q4_0)` クラスのモデルを RTX 3090 (VRAM 24GB) 環境で安定稼働させるための **LM Studio ロード設定およびデフォルト値からの変更点** をまとめたものです。

特に、API経由での連続対話時に発生しやすい「メインメモリ（システムRAM）の異常消費・肥大化」および「モデルの重複ロード」を防ぎ、VRAMのみで高速かつ安定した推論を維持することを目的としています。

---

## 検証環境・対象モデル
- **対象モデル**: `gemma-4-26b-a4b-instruct-qat` (GGUF / Q4_0, MoEアーキテクチャ)
- **検証GPU**: NVIDIA GeForce RTX 3090 (VRAM 24GB)
- **検証RAM**: システムメモリ 48GB
- **稼働実績**: VRAM 約16.9GB / 24.0GB で常駐、10往復連続対話時のメインメモリ増加は 2GB 未満で安定稼働

---

## 1. モデルロード設定（デフォルト値からの変更ポイント）

LM Studio のモデルロード詳細画面（`Show advanced settings` を ON にした状態）で、以下の項目をデフォルト値から変更します。

### 基本・メモリ制御設定
- **コンテキスト長 (`--ctx-size`)**: `4096`、LLMが長考するような複雑な問題が多い場合は12288くらいに増やしてください
  - *意図*: EVO8は直近3往復の単文・深掘り対話を前提としているため、過剰なKVキャッシュ確保を防ぎVRAMに十分な余力を残します。
- **モデルをメモリに保持 (`mlock`)**: `OFF`（デフォルトから変更）
  - *意図*: VRAM内にモデルが収まっているにもかかわらず、システムRAM側へ約10GB以上のメモリが固定確保（漏れ出し）される現象を防止します。
- **mmap() を試行**: `OFF`（デフォルトから変更）
  - *意図*: `mlock` と同様に、システムRAM側への意図しないキャッシュ展開を防ぎ、メインメモリへの影響を最小化します。
- **GPUオフロード**: `30`（最大値 / 全レイヤーをGPUに配置）
- **KVキャッシュをGPUメモリにオフロード**: `ON`
- **Flash Attention**: `ON`
- **MoE関連設定**:
  - `Number of layers for which to force MoE weights onto CPU`: `0`
  - `MoE Expert Cache (MiB)`: `0`
  - `エキスパート数`: `8`

---

## 2. llama.cpp Arguments Override（最重要変更点）

`llama.cpp Arguments Override` を **ON** にし、Gemma 4 系モデルと API サーバーの組み合わせで発生するシステムRAMの急激な圧迫（チェックポイント肥大化・並列スロット確保）を無効化します。

### LM STUDIO CONFIGURATIONS（デフォルト引数の無効化）
以下の3項目のチェックボックスを **OFF**（取り消し線状態）にします。
- `[OFF]` `--ctx-checkpoints 32`
- `[OFF]` `--parallel 4`
- `[OFF]` `--load-mode none`（環境により `mlock` になっている場合も必ず OFF にする）

### ADDITIONAL ARGUMENTS（上書き引数の追加）
`+ Add argument` から以下の2項目を追加します。
- `--ctx-checkpoints` : `0`
  - *意図*: 1ターンごとにメインメモリ側へ巨大なコンテキストチェックポイントが蓄積され、数往復でシステムRAMが枯渇する現象を完全に停止させます。
- `--parallel` : `1`
  - *意図*: 1対1の音声対話では複数同時リクエスト用のスロット確保が不要なため、1に固定してメモリ消費を削減します。

> **適用時の注意**: 画面左下の `Remember settings for gemma-4-26b-a4b-instruct-qat` にチェックを入れ、必ず右下の **「モデルを読み込む」** ボタンを実行して再ロードしてください。

---

## 3. ローカルサーバー設定（Developer タブ / Server Settings）

LM Studio 左メニューの `Developer` (`<>` アイコン) → 右側 `Server Settings` で以下を設定します。

- **ジャストインタイムモデルロード (JIT Model Loading)**: `OFF`（デフォルトから変更）
  - *意図*: EVO8（API経由）からのリクエスト時に、VRAM上のロード済みモデルとは別に「2体目のモデル」がメインメモリ側へ自動重複ロードされる事故を防止します。

Copyright (c) 2026 Studio Overclock_Rebellion / Kyoumei Ai

2026/12/13
---

## 4. LLM / 開発者向け 設定差分サマリー（構造化メモ）

他のLLMや自動化スクリプトがこの環境設定を参照・再現するための要約データです。

```yaml
model: gemma-4-26b-a4b-instruct-qat (Q4_0)
lm_studio_load_overrides:
  context_length: 4096/12288
  gpu_offload: max (30 layers)
  kv_cache_gpu_offload: true
  flash_attention: true
  keep_model_in_memory_mlock: false      # Changed from default
  try_mmap: false                        # Changed from default
  force_moe_layers_to_cpu: 0
  moe_expert_cache_mib: 0
llama_cpp_arguments_override:
  enabled: true
  disabled_default_flags:
    - "--ctx-checkpoints 32"
    - "--parallel 4"
    - "--load-mode"
  additional_arguments:
    "--ctx-checkpoints": "0"             # Prevents RAM spike per turn
    "--parallel": "1"                    # Single-user voice dialogue optimization
lm_studio_server_settings:
  jit_model_loading: false               # Prevents duplicate model loading into RAM
```
