export const groups = {
    "学習と推論": {
        gelu: "tanh 近似の GELU。入力はランク 1〜4 の FP32。±10 でクランプする。一次勾配は backward に ops または fused を指定。",
        rmsNorm: "最終軸で RMS 正規化する。weight は最終軸と同じ長さの学習可能なスケール。epsilon の既定値は 1e-6。",
        gatedGelu: "GELU(x gateᵀ) と x upᵀ の要素積。x は [M,K]、gate と up は [N,K]。勾配記録中は通常演算で計算する。",
        rope: "前半と後半を組にして回転する。cos と sin は [T,1,D]、[1,T,1,D] または [B,T,1,D]。回転しない次元には 1 と 0 を使う。",
        attention: "Q・K・V は [T,H,D] または [B,T,H,D]。causal は既定で true。Q のヘッド数は KV のヘッド数の倍数。可変長バッチは lengths で指定する。",
        createKVCache: "推論専用。pageSize で遅延確保するトークン数、retentionWindow で保持する因果窓を指定する。truncate で一致した接頭辞まで戻せる。終了時に dispose を呼ぶ。",
        cachedAttention: "追記済みの KV に対してクエリを計算する。推論専用。学習時は通常の attention を使う。",
        loraLinear: "xWᵀ + (α/r) xAᵀBᵀ を計算。W は [N,K]、A は [r,K]、B は [N,r]。Optimizer の変数リストに A と B を渡す。固定 INT4・INT8 基底にも対応。",
        fakeQuantize: "QAT 用。FP32 の行列を量子化して浮動小数点に戻し、近似勾配を通す。更新対象は元の FP32 変数。"
    },
    "保存と再開": {
        saveCheckpoint: "更新完了後にモデル識別子、学習可能な FP32 変数、Optimizer 状態、任意の JSON メタデータを Blob に保存。変数順は minimize と合わせる。全体をメモリ上で組み立てる。",
        restoreCheckpoint: "同じモデル、変数順、キー、形状を用意して復元。戻り値の optimizer を次の更新で使う。古い Optimizer は成功後に解放する。データ位置は metadata から復元。",
        saveWeights: "重みだけを保存する。既定形式は tensoredge。MemorySink なら data は Blob。外部保存先では undefined。safetensors は独立した manifest を返さない。",
        openWeights: "メタデータを開いて WeightModel を返す。必要な名前だけを load または open し、使用後はモデルを dispose する。",
        loadWeights: "全重みを読み込む。戻り値の Tensor は呼び出し側が解放する。大きなモデルでは openWeights で必要な部分だけを開く。",
        WeightModel: "openWeights が返す重み一覧。keys と info で名前と形状を確認できる。open したハンドルと load した Tensor は個別に解放する。",
        Weight: "WeightModel.open で取得するハンドル。ページ単位の gather、先読み、ストリーミングに利用する。使用後は dispose する。",
        MemorySink: "メモリ上の連続した書き込み先。close 後に blob() で結果を取得する。巨大なデータには独自の DataSink を検討する。",
        dataSource: "ファイルや URL から指定範囲を読む。HTTP では Range に対する 206 と一致する Content-Range が必要。"
    },
    "重みと量子化": {
        weight: "2次元の重みを WebGPU 上に配置する。形状は [行, 列]。連続配置と行単位の分割配置を指定できる。",
        quantize: "行列を int4-signed、int4-offset、int8-signed のいずれかで圧縮。固定重みとして扱う。元の Tensor と結果は個別に解放する。",
        dequantize: "圧縮した重みを展開する。既定の dtype は float32。展開後の領域を確保できるか事前に確認する。",
        isQuantized: "この Tensor が量子化ストレージを使うか判定。論理 dtype から圧縮の有無は判断できない。",
        storageInfo: "形状、配置、格納形式を取得。groupSize や scaleDtype は非量子化時に未設定。standard は通常の Tensor。",
        readWeightChunks: "重みの部分データをオフセット順にコールバックへ渡す。packed と scales を分けて読める。完了まで対象を保持する。",
        createRowCache: "バイト上限を指定して CPU 行キャッシュを作る。info で統計を取得し、clear で所有する行を解放する。",
        cacheInfo: "指定した Weight のキャッシュ統計を調べる。再読込や退避の頻度を確認する際に使う。",
        RowStorage: "互換用の低水準クラス。通常は weight または WeightModel を通して作成する。"
    },
    "メモリ": {
        memory: "TE.js 管理分をバイト単位で取得。usedBytes は使用中、pooledBytes は再利用待ち。ブラウザ全体や OS の使用量は含まない。",
        beginMemoryProfile: "バックエンド全体のピークを計測する。終了時は finally で戻り値の end() を呼ぶ。他の同時実行処理も含む。",
        getMemoryPolicy: "現在のバッファ、転送、キャッシュ上限のスナップショットを取得する。設定変更前に保存しておく。",
        setMemoryPolicy: "バイト単位で制限を指定する。maxPoolBytes は空きプールの上限。端末全体のメモリ上限にはならない。",
        clearBufferPool: "未使用のプールを解放する。生存中の Tensor と重みの行キャッシュは維持される。",
        withStorageBatch: "同期のコールバックをまとめて実行する。非同期の読み込みは外で完了させておく。"
    },
    "精度と最適化": {
        getPrecision: "auto、mixedStorage、nativeF16 の状態を取得する。nativeF16 はデバイスの対応状況。",
        setPrecision: "混合精度ポリシーを設定。mixedStorage の round と fp32 には auto と shader-f16 対応が必要。既定は off。",
        matMulPlan: "論理 dtype を指定し、行列積に使う格納型と累積型を確認する。",
        getOptimizationPolicy: "バックエンドの現在の最適化設定をコピーする。変更後に元へ戻すために保持できる。",
        setOptimizationPolicy: "prefill は off、tile、auto。量子化行列積は形状に応じた auto または個別設定。推論の最適化は実験的で、端末によって効果が異なる。",
        getLastQuantizedMatMul: "最後に選択された量子化行列積の経路を取得。初回選択前は null。GPU 完了の通知には使えない。",
        getPrefillStats: "Prefill の実行経路ごとの累積 dispatch 数を取得する。処理時間は別途計測する。",
        getQuantizedMatMul: "互換用。現在要求している scalar または packed を返す。実際の選択は getLastQuantizedMatMul で確認。",
        setQuantizedMatMul: "互換用。scalar または packed を設定し、prefill と追加の調整をリセット。新規コードでは setOptimizationPolicy を推奨。"
    },
    "バックエンド": {
        webgpu: "WebGPU 拡張の名前空間。先に await tf.setBackend('webgpu') の成功を確認し、await tf.ready() を呼ぶ。",
        TensorEdgeError: "ストレージや重み I/O の例外。code、operation、details を参照する。通常の TypeError なども発生するため、未知の例外は再送出する。",
        WebGPUBackend: "TF.js 由来の WebGPU バックエンド実装。tf.backend() から現在のバックエンドにアクセスできる。内部フィールドへの依存は避ける。",
        webgpu_util: "TF.js 由来の WebGPU カーネル開発用ユーティリティ。モデル作成時は公開演算を優先する。"
    }
};
