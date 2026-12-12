import os
import sys
import os

# スクリプト自身が置いてあるフォルダの絶対パスを取得
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==========================================
# 【重要】RTX GPU用 DLLパスの自動登録（配布用ユニバーサル処理）
# ==========================================
def register_nvidia_dlls():
    venv_dir = os.path.dirname(sys.executable)
    site_packages = os.path.abspath(os.path.join(venv_dir, "..", "Lib", "site-packages"))
    nvidia_base = os.path.join(site_packages, "nvidia")
    if os.path.isdir(nvidia_base):
        dll_dirs = []
        for root_dir, dirs, _ in os.walk(nvidia_base):
            if "bin" in dirs:
                bin_path = os.path.join(root_dir, "bin")
                dll_dirs.append(bin_path)
                if hasattr(os, "add_dll_directory"):
                    try:
                        os.add_dll_directory(bin_path)
                    except Exception:
                        pass
        if dll_dirs:
            os.environ["PATH"] = os.pathsep.join(dll_dirs) + os.pathsep + os.environ.get("PATH", "")

register_nvidia_dlls()

import collections
import threading
import time
import io
import requests
import tkinter as tk
from PIL import Image, ImageTk
import sounddevice as sd
import numpy as np
import pygame
import soundfile as sf
import re  # ← ファイル上部の import 群に追加
from faster_whisper import WhisperModel

pygame.mixer.init()

# ==========================================
# 設定エリア
# ==========================================
LM_STUDIO_URL = "http://localhost:1234/v1/chat/completions"

# LM Studio 推論・サンプリング設定
LM_TEMPERATURE = 0.6
LM_MAX_TOKENS = -1   # 応答長の制限 OFF
LM_TOP_K = 40             # Top K サンプリング
LM_REPEAT_PENALTY = 1.00 # 繰り返しペナルティ
LM_TOP_P = 0.90           # Top P サンプリング
LM_MIN_P = 0.05           # Min P サンプリング

SYSTEM_INSTRUCTION = (
    #"内部の思考も含め、返答は必ず日本語のみで行い、英語は絶対に使わないでください。"
    #"あなたの名前は”ステラ”です。ステラはユーザーを”貴方”と呼びます。"
    "確証がない情報や知らない事実については推測で補わず、「分かりません」「確認できません」と正直に伝えてください。"
    "ユーザーの音声入力に誤変換と思われる言葉がある場合は、確認を挟まず最も自然な言葉に脳内補完して直接回答してください。また、ユーザーが言葉を訂正した場合は、訂正前の質問の意図も引き継いで回答してください。"
    #"ユーザーはあなたの部下です。今まさに何度も死んで攻略する「死に覚えゲーム」をプレイ中です。"
    #"あなたはユーザーを否定的に捉えその行動を低評価します。"
    #"画面は見えていないため、死因や戦況を勝手に推測して長々と語らず、短い一言に対して呆れたり鋭く突っ込んだりして、必ず1〜2文で短く返答しなさい。"
    # "音声で読み上げるため、絵文字や記号の羅列は使わずに答えてください。"
   
   
)

VOICEVOX_URL = "http://127.0.0.1:50021"
VOICEVOX_SPEAKER = 14  # 14: 冥鳴ひまり（ノーマル）

# "base" または "small" が配布用にはおすすめ（CPUでも速く、RTXなら一瞬）
WHISPER_MODEL_SIZE = "small"#WHISPER_MODEL_SIZE = "large-v3-turbo"

RATE = 16000
CHANNELS = 1

# AUTO-MIC（自動音声検知）設定
AUTO_MIC_THRESHOLD = 0.010       # 音声検知しきい値（RMS）※マイク感度に合わせて調整可
AUTO_MIC_SILENCE_SEC = 2.0       # 話し終わりと判定する無音時間（秒）
AUTO_MIC_PRE_BUFFER_SEC = 0.35   # 話し始めの頭切れ防止用プリバッファ（秒）
AUTO_MIC_MIN_SPEECH_SEC = 0.35   # 短すぎるノイズを除外する最小発話時間（秒）

# OBS表示用字幕ファイル出力設定（配信者用）
OBS_SUBTITLE_ENABLED = True
OBS_SUBTITLE_USER_FILE = "obs_sub_user.txt"
OBS_SUBTITLE_AI_FILE = "obs_sub_stella.txt"
OBS_SUBTITLE_USER_CLEAR_SEC = 7.0    # ユーザー字幕が自動で消えるまでの秒数（0以下で自動消去OFF）
OBS_SUBTITLE_AI_CLEAR_SEC = 5.0      # ステラ字幕が発話終了後に自動で消えるまでの秒数（0以下で自動消去OFF）


# ==========================================
# アプリケーション本体
# ==========================================
class StellaCompanionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Stella_Partner (Local)")
        self.root.geometry("650x950")
        self.root.resizable(True, True)
        self.root.attributes("-topmost", True)
        self.root.configure(bg="#0d0f14")

        self.is_recording = False
        self.is_transcribing = False
        self.is_thinking = False
        self.is_speaking = False
        self.auto_mic_enabled = False
        self.auto_mic_capturing = False
        self.auto_mic_lock = threading.Lock()

        self.recorded_chunks = []
        self._offsetx = 0
        self._offsety = 0
        self.device_mode = "準備中"

        self.current_user_text = ""
        self.current_ai_text = ""

        self.chat_history = [
            {"role": "system", "content": SYSTEM_INSTRUCTION}
        ]

        # 口パク画像読み込み

        self.img_mouths = [
            self.load_image("mouth_0_close.png"),
            self.load_image("mouth_1_small.png"),
            self.load_image("mouth_2_mid.png"),
            self.load_image("mouth_3_open.png"),
        ]
        self.img_idle = self.img_mouths[0]
        
        # 上部：キャラクター＆ステータス表示エリア（ドラッグ移動対応）
        self.canvas = tk.Canvas(root, bg="#0d0f14", height=445, highlightthickness=0)
        self.canvas.pack(fill=tk.X, side=tk.TOP)

        self.char_sprite = self.canvas.create_image(325, 220, image=self.img_idle)

        self.status_text = self.canvas.create_text(
            325, 425, text="音声エンジンを初期化中...",
            fill="#94a3b8", font=("Meiryo", 11, "bold")
        )

        # 下部：コピペ可能な字幕＆テキストチャットエリア
        self.subtitle_frame = tk.Frame(root, bg="#0d0f14")
        self.subtitle_frame.pack(fill=tk.BOTH, expand=True, padx=24, pady=(5, 20))

        # --- You（マイク書き起こし / 送信テキスト）エリア ---
        user_header = tk.Frame(self.subtitle_frame, bg="#0d0f14")
        user_header.pack(fill=tk.X, pady=(0, 4))

        tk.Label(
            user_header, text="You:", fg="#38bdf8", bg="#0d0f14",
            font=("Meiryo", 12, "bold")
        ).pack(side=tk.LEFT)

        self.btn_copy_user = tk.Label(
            user_header, text="Copy", bg="#1e293b", fg="#cbd5e1",
            font=("Meiryo", 9, "bold"), padx=10, pady=2, cursor="hand2"
        )
        self.btn_copy_user.pack(side=tk.RIGHT)
        self.btn_copy_user.bind("<Button-1>", lambda e: self.copy_to_clipboard(self.current_user_text, self.btn_copy_user))

        self.text_user = tk.Text(
            self.subtitle_frame, height=4, bg="#151922", fg="#f1f5f9",
            font=("Meiryo", 12, "bold"), wrap=tk.WORD, relief=tk.FLAT,
            highlightthickness=1, highlightbackground="#1e3a5f", highlightcolor="#38bdf8",
            padx=10, pady=8, insertbackground="#ffffff", selectbackground="#0284c7"
        )
        self.text_user.pack(fill=tk.X, pady=(0, 12))
        self.set_textbox_content(self.text_user, "...")

        # --- 1行テキストチャット入力欄（右クリック貼り付け対応） ---
        input_frame = tk.Frame(self.subtitle_frame, bg="#0d0f14")
        input_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=(12, 0))

        self.chat_entry = tk.Entry(
            input_frame, bg="#151922", fg="#ffffff",
            font=("Meiryo", 11), relief=tk.FLAT,
            highlightthickness=1, highlightbackground="#334155", highlightcolor="#38bdf8",
            insertbackground="#ffffff", selectbackground="#0284c7"
        )
        self.chat_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=6, padx=(0, 8))
        self.chat_entry.bind("<Return>", self.send_text_message)
        self.chat_entry.bind("<Button-3>", self.show_entry_context_menu)

        self.btn_send = tk.Label(
            input_frame, text="送信", bg="#0284c7", fg="#ffffff",
            font=("Meiryo", 10, "bold"), padx=14, pady=6, cursor="hand2"
        )
        self.btn_send.pack(side=tk.LEFT, padx=(0, 8))
        self.btn_send.bind("<Button-1>", self.send_text_message)

        self.btn_mic = tk.Label(
            input_frame, text="🎤 録音", bg="#1e293b", fg="#f8fafc",
            font=("Meiryo", 10, "bold"), padx=12, pady=6, cursor="hand2"
        )
        self.btn_mic.pack(side=tk.RIGHT)
        self.btn_mic.bind("<Button-1>", self.toggle_mic_button)

        # --- ステラ（LLM回答）エリア ---
        ai_header = tk.Frame(self.subtitle_frame, bg="#0d0f14")
        ai_header.pack(fill=tk.X, pady=(0, 4))

        tk.Label(
            ai_header, text="ステラ:", fg="#f43f5e", bg="#0d0f14",
            font=("Meiryo", 12, "bold")
        ).pack(side=tk.LEFT)

        self.btn_copy_ai = tk.Label(
            ai_header, text="Copy", bg="#1e293b", fg="#cbd5e1",
            font=("Meiryo", 9, "bold"), padx=10, pady=2, cursor="hand2"
        )
        self.btn_copy_ai.pack(side=tk.RIGHT)
        self.btn_copy_ai.bind("<Button-1>", lambda e: self.copy_to_clipboard(self.current_ai_text, self.btn_copy_ai))

        self.text_ai = tk.Text(
            self.subtitle_frame, bg="#17131a", fg="#ffffff",
            font=("Meiryo", 14, "bold"), wrap=tk.WORD, relief=tk.FLAT,
            highlightthickness=1, highlightbackground="#881337", highlightcolor="#f43f5e",
            padx=10, pady=8, insertbackground="#ffffff", selectbackground="#be123c"
        )
        self.text_ai.pack(fill=tk.BOTH, expand=True)
        self.set_textbox_content(self.text_ai, "...")

        # イベントバインド
        self.canvas.bind("<Button-1>", self.click_canvas)
        self.canvas.bind("<B1-Motion>", self.drag_window)
        self.canvas.bind("<ButtonRelease-1>", self.release_canvas)
        self.root.bind("<Configure>", self.on_window_resize)
        self.root.bind("<KeyPress-space>", self.start_record_event)
        self.root.bind("<KeyRelease-space>", self.stop_record_event)

        # 右上：閉じるボタン
        self.close_btn = tk.Label(root, text="✕", bg="#1e293b", fg="#cbd5e1", font=("Arial", 11, "bold"), cursor="hand2")
        self.close_btn.place(relx=1.0, y=8, x=-35, width=26, height=26)
        self.close_btn.bind("<Button-1>", self.close_app)

        # 右側・口パク画像中心高さ（y=220）：丸形 AUTO-MIC トグルボタン（初期OFF）
        self.auto_mic_btn = tk.Canvas(
            root, width=80, height=80, bg="#0d0f14",
            highlightthickness=0, cursor="hand2"
        )
        self.auto_mic_btn.place(relx=1.0, x=-92, y=180, width=80, height=80)
        self.auto_mic_circle = self.auto_mic_btn.create_oval(
            4, 4, 76, 76, fill="#151922", outline="#475569", width=2
        )
        self.auto_mic_label = self.auto_mic_btn.create_text(
            40, 33, text="AUTO-MIC", fill="#888888",
            font=("Meiryo", 8, "bold")
        )
        self.auto_mic_sub = self.auto_mic_btn.create_text(
            40, 51, text="OFF", fill="#666666",
            font=("Meiryo", 8, "bold")
        )
        self.auto_mic_btn.bind("<Button-1>", self.toggle_auto_mic)

        # OBS字幕ファイルの初期化（起動時に空ファイルを生成）
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.obs_user_sub_path = os.path.join(base_dir, OBS_SUBTITLE_USER_FILE)
        self.obs_ai_sub_path = os.path.join(base_dir, OBS_SUBTITLE_AI_FILE)
        self._obs_user_sub_seq = 0
        self._obs_ai_sub_seq = 0
        self._obs_sub_lock = threading.Lock()
        self.write_obs_subtitle(self.obs_user_sub_path, "")
        self.write_obs_subtitle(self.obs_ai_sub_path, "")

        self.animate_tick = 0
        self.update_animation()

        threading.Thread(target=self._init_whisper, daemon=True).start()

    def write_obs_subtitle(self, filepath, text):
        """OBS表示用の字幕テキストファイルを安全に書き出す"""
        if not OBS_SUBTITLE_ENABLED:
            return
        tmp_path = filepath + ".tmp"
        for _ in range(3):
            try:
                with open(tmp_path, "w", encoding="utf-8") as f:
                    f.write(text)
                os.replace(tmp_path, filepath)
                return
            except PermissionError:
                time.sleep(0.05)
            except Exception as e:
                print(f"[Warn] OBS字幕ファイル書き込みエラー ({filepath}): {e}")
                break
        try:
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(text)
        except Exception as e:
            print(f"[Warn] OBS字幕ファイル直接書き込みエラー ({filepath}): {e}")

    def schedule_obs_subtitle_clear(self, target, delay_sec):
        """指定秒数後にOBS字幕を空文字で消去するタイマーを予約する（世代チェック付き）"""
        if not OBS_SUBTITLE_ENABLED or delay_sec <= 0:
            return
        with self._obs_sub_lock:
            if target == "user":
                expected_seq = self._obs_user_sub_seq
                filepath = self.obs_user_sub_path
            else:
                expected_seq = self._obs_ai_sub_seq
                filepath = self.obs_ai_sub_path

        def _clear_if_latest():
            with self._obs_sub_lock:
                current_seq = self._obs_user_sub_seq if target == "user" else self._obs_ai_sub_seq
                if current_seq != expected_seq:
                    return
                if target == "ai" and self.is_speaking:
                    return
            self.write_obs_subtitle(filepath, "")

        timer = threading.Timer(delay_sec, _clear_if_latest)
        timer.daemon = True
        timer.start()

    def close_app(self, event=None):
        """自動マイクを安全に停止してアプリを終了"""
        self.auto_mic_enabled = False
        self.is_recording = False
        with self._obs_sub_lock:
            self._obs_user_sub_seq += 1
            self._obs_ai_sub_seq += 1
        self.write_obs_subtitle(self.obs_user_sub_path, "")
        self.write_obs_subtitle(self.obs_ai_sub_path, "")
        sys.exit(0)

    def get_idle_status_text(self):
        """現在のマイクモードに応じた待機ステータスメッセージを返す"""
        if self.auto_mic_enabled:
            return f"[AUTO-MIC ON] 話しかけるだけでOK ({self.device_mode})"
        return f"[Space長押し] または下のチャット欄で話す ({self.device_mode})"

    def update_auto_mic_button(self):
        """AUTO-MIC 丸形ボタンの点灯／消灯表示を更新する"""
        if self.auto_mic_enabled:
            if self.auto_mic_capturing:
                # 音声検知・自動録音中（高輝度レッド＋白リング）
                self.auto_mic_btn.itemconfig(self.auto_mic_circle, fill="#ef4444", outline="#ffffff", width=3)
                self.auto_mic_btn.itemconfig(self.auto_mic_label, fill="#ffffff")
                self.auto_mic_btn.itemconfig(self.auto_mic_sub, text="REC", fill="#fef08a")
            else:
                # ON・自動待機中（赤点灯）
                self.auto_mic_btn.itemconfig(self.auto_mic_circle, fill="#dc2626", outline="#f87171", width=2)
                self.auto_mic_btn.itemconfig(self.auto_mic_label, fill="#ffffff")
                self.auto_mic_btn.itemconfig(self.auto_mic_sub, text="ON", fill="#fee2e2")
        else:
            # OFF（消灯・ミュート）
            self.auto_mic_btn.itemconfig(self.auto_mic_circle, fill="#2b2b2b", outline="#555555", width=2)
            self.auto_mic_btn.itemconfig(self.auto_mic_label, fill="#888888")
            self.auto_mic_btn.itemconfig(self.auto_mic_sub, text="OFF", fill="#666666")

    def toggle_auto_mic(self, event=None):
        """AUTO-MIC の ON / OFF を切り替える"""
        self.root.focus_set()
        if not hasattr(self, "whisper"):
            return
        if self.is_recording:
            return

        self.auto_mic_enabled = not self.auto_mic_enabled
        if self.auto_mic_enabled:
            self.update_auto_mic_button()
            if not self.is_thinking and not self.is_speaking and not self.is_transcribing:
                self.set_status(self.get_idle_status_text())
            threading.Thread(target=self._auto_mic_worker, daemon=True).start()
        else:
            self.auto_mic_capturing = False
            self.update_auto_mic_button()
            if not self.is_thinking and not self.is_speaking and not self.is_transcribing:
                self.set_status(self.get_idle_status_text())

    def _auto_mic_worker(self):
        """AUTO-MIC ON 中の常時監視・自動録音ワーカー"""
        with self.auto_mic_lock:
            if not self.auto_mic_enabled:
                return

            blocksize = int(RATE * 0.05)  # 50ms 単位で監視
            pre_maxlen = max(1, int(AUTO_MIC_PRE_BUFFER_SEC / 0.05))
            pre_buffer = collections.deque(maxlen=pre_maxlen)
            speech_chunks = []
            silence_sec = 0.0
            speech_sec = 0.0
            in_speech = False

            try:
                with sd.InputStream(
                    samplerate=RATE,
                    channels=CHANNELS,
                    dtype='int16',
                    blocksize=blocksize
                ) as stream:
                    while self.auto_mic_enabled:
                        data, _ = stream.read(blocksize)

                        # 思考中・発話中・書き起こし中・手動録音中は一時待機してバッファをクリア
                        if self.is_thinking or self.is_speaking or self.is_transcribing or self.is_recording:
                            if in_speech:
                                in_speech = False
                                self.auto_mic_capturing = False
                                speech_chunks = []
                                silence_sec = 0.0
                                speech_sec = 0.0
                                self.root.after(0, self.update_auto_mic_button)
                            pre_buffer.clear()
                            continue

                        chunk_float = data.flatten().astype(np.float32) / 32768.0
                        rms = float(np.sqrt(np.mean(chunk_float ** 2)))

                        if not in_speech:
                            pre_buffer.append(data.copy())
                            if rms >= AUTO_MIC_THRESHOLD:
                                in_speech = True
                                self.auto_mic_capturing = True
                                speech_chunks = list(pre_buffer)
                                pre_buffer.clear()
                                silence_sec = 0.0
                                speech_sec = 0.05
                                self.root.after(0, self.update_auto_mic_button)
                                self.set_status("Listening... (AUTO-MIC 音声検知中)")
                                self.current_user_text = ""
                                self.current_ai_text = ""
                                self.root.after(0, lambda: self.set_textbox_content(self.text_user, "..."))
                                self.root.after(0, lambda: self.set_textbox_content(self.text_ai, "..."))
                        else:
                            speech_chunks.append(data.copy())
                            if rms >= AUTO_MIC_THRESHOLD:
                                silence_sec = 0.0
                                speech_sec += 0.05
                            else:
                                silence_sec += 0.05

                            # 話し終わってから AUTO_MIC_SILENCE_SEC 秒の無音で自動送信
                            if silence_sec >= AUTO_MIC_SILENCE_SEC:
                                in_speech = False
                                self.auto_mic_capturing = False
                                self.root.after(0, self.update_auto_mic_button)

                                if speech_sec >= AUTO_MIC_MIN_SPEECH_SEC:
                                    captured = list(speech_chunks)
                                    speech_chunks = []
                                    self.is_transcribing = True
                                    self.set_status("聞き取り中...")
                                    threading.Thread(
                                        target=self._process_voice,
                                        args=(captured,),
                                        daemon=True
                                    ).start()
                                else:
                                    speech_chunks = []
                                    self.set_status(self.get_idle_status_text())

            except Exception as e:
                print("AUTO-MIC Stream Error:", e)
                self.auto_mic_enabled = False
                self.auto_mic_capturing = False
                self.root.after(0, self.update_auto_mic_button)
                self.set_status("AUTO-MIC マイクエラー...")
                time.sleep(2.0)
                if not self.is_thinking and not self.is_speaking and not self.is_transcribing:
                    self.set_status(self.get_idle_status_text())
            finally:
                self.auto_mic_capturing = False
                self.root.after(0, self.update_auto_mic_button)
                if not self.is_thinking and not self.is_speaking and not self.is_transcribing and not self.is_recording:
                    self.set_status(self.get_idle_status_text())

    def show_entry_context_menu(self, event):
        """入力欄の右クリックメニュー（貼り付け）を表示する"""
        self.chat_entry.focus_set()
        menu = tk.Menu(
            self.root, tearoff=0, bg="#2d3748", fg="#ffffff",
            activebackground="#0284c7", activeforeground="#ffffff",
            font=("Meiryo", 10)
        )
        menu.add_command(label="貼り付け", command=self.paste_to_entry)
        menu.tk_popup(event.x_root, event.y_root)

    def paste_to_entry(self):
        """クリップボードの文字を入力欄のカーソル位置に貼り付ける"""
        try:
            clip_text = self.root.clipboard_get()
            clip_text = clip_text.replace("\r\n", " ").replace("\n", " ")
            if self.chat_entry.selection_present():
                self.chat_entry.delete(tk.SEL_FIRST, tk.SEL_LAST)
            self.chat_entry.insert(tk.INSERT, clip_text)
        except tk.TclError:
            pass

    def set_textbox_content(self, widget, text):
        """読み取り専用状態を維持しつつテキストを更新する"""
        widget.config(state=tk.NORMAL)
        widget.delete("1.0", tk.END)
        widget.insert("1.0", text)
        widget.config(state=tk.DISABLED)

    def copy_to_clipboard(self, text, btn_widget):
        """クリップボードへ全文コピーしてボタンの色で通知する"""
        if not text or text == "...":
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.root.update()
        self.root.focus_set()

        btn_widget.config(text="Copied!", bg="#16a34a", fg="#ffffff")
        self.root.after(1500, lambda: btn_widget.config(text="Copy", bg="#2d3748", fg="#e2e8f0"))

    def _init_whisper(self):
        dummy_audio = np.zeros(int(RATE * 0.2), dtype=np.float32)
        try:
            model = WhisperModel(WHISPER_MODEL_SIZE, device="cuda", compute_type="float16")
            segments, _ = model.transcribe(dummy_audio, language="ja")
            list(segments)
            self.whisper = model
            self.device_mode = "RTX GPU"
        except Exception as gpu_err:
            print(f"[Info] GPUモード不可のためCPUモードへ自動切替する: {gpu_err}")
            model = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")
            segments, _ = model.transcribe(dummy_audio, language="ja")
            list(segments)
            self.whisper = model
            self.device_mode = "CPU"

        print(f"[OK] Whisper起動完了 ({self.device_mode} モード)")
        self._startup_greeting()  # ← ここを変更（待機表示の代わりに起動挨拶を走らせる！）

    def _startup_greeting(self):
        """起動完了時にステラの第一声を再生し、会話履歴の型を確定させる"""
        first_greeting = "……接続完了。貴方のほうは準備はできていますか"

        # 最初から「正しい日本語の1往復」を履歴に入れておくことで、
        # 次からの会話で400エラーや英語暴走が起きるのを防ぐ！
        self.chat_history.append({"role": "user", "content": "準備はいいか？"})
        self.chat_history.append({"role": "assistant", "content": first_greeting})

        self.current_ai_text = first_greeting
        self.is_speaking = True
        self.is_thinking = False
        self.play_voicevox(first_greeting)

    def set_status(self, text):
        self.root.after(0, lambda: self.canvas.itemconfig(self.status_text, text=text))

    def on_window_resize(self, event):
        if event.widget == self.root:
            w = self.root.winfo_width()
            self.canvas.coords(self.char_sprite, w // 2, 220)
            self.canvas.coords(self.status_text, w // 2, 425)

    def load_image(self, path):
        full_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
        
        if os.path.exists(full_path):
            img = Image.open(full_path).convert("RGBA").resize((430, 430), Image.Resampling.LANCZOS)
        else:
            img = Image.new("RGBA", (430, 430), (45, 52, 64, 255))
        return ImageTk.PhotoImage(img)

    def click_canvas(self, event):
        self.root.focus_set()
        self._offsetx = event.x
        self._offsety = event.y

    def drag_window(self, event):
        x = self.root.winfo_pointerx() - self._offsetx
        y = self.root.winfo_pointery() - self._offsety
        self.root.geometry(f"+{x}+{y}")

    def release_canvas(self, event):
        if self.is_recording:
            self.stop_recording()

    def start_record_event(self, event):
        if self.root.focus_get() == self.chat_entry:
            return
        if self.auto_mic_enabled:
            return
        if not self.is_recording and not self.is_transcribing and not self.is_thinking and not self.is_speaking and hasattr(self, "whisper"):
            self.start_recording()

    def stop_record_event(self, event):
        if self.root.focus_get() == self.chat_entry:
            return
        if self.is_recording:
            self.stop_recording()

    def toggle_mic_button(self, event=None):
        """クリックで録音開始・停止を切り替えるトグルスイッチ（IME対策）"""
        self.root.focus_set()
        if self.auto_mic_enabled:
            return

        if self.is_recording:
            self.stop_recording()
        elif not self.is_transcribing and not self.is_thinking and not self.is_speaking and hasattr(self, "whisper"):
            self.start_recording()

    def start_recording(self):
        self.is_recording = True
        self.recorded_chunks = []
        self.set_status("Listening... (話しかけてね / もう一度クリックで送信)")
        self.root.after(0, lambda: self.btn_mic.config(text="⏹ 停止", bg="#dc2626", fg="#ffffff"))
        self.current_user_text = ""
        self.current_ai_text = ""
        self.set_textbox_content(self.text_user, "...")
        self.set_textbox_content(self.text_ai, "...")
        threading.Thread(target=self._record_worker, daemon=True).start()

    def _audio_callback(self, indata, frames, time_info, status):
        if self.is_recording:
            self.recorded_chunks.append(indata.copy())

    def _record_worker(self):
        with sd.InputStream(samplerate=RATE, channels=CHANNELS, dtype='int16', callback=self._audio_callback):
            while self.is_recording:
                sd.sleep(50)
        self.is_transcribing = True
        threading.Thread(target=self._process_voice, daemon=True).start()

    def stop_recording(self):
        self.is_recording = False
        self.set_status("聞き取り中...")
        self.root.after(0, lambda: self.btn_mic.config(text="🎤 録音", bg="#334155", fg="#f8fafc"))

    def send_text_message(self, event=None):
        """1行チャット欄からのテキスト送信処理"""
        if self.is_recording or self.is_transcribing or self.is_thinking or self.is_speaking:
            return
        user_text = self.chat_entry.get().strip()
        if not user_text:
            return

        self.chat_entry.delete(0, tk.END)
        self.root.focus_set()
        threading.Thread(target=self._send_to_llm, args=(user_text,), daemon=True).start()

    def _process_voice(self, chunks=None):
        self.is_transcribing = True
        try:
            target_chunks = chunks if chunks is not None else self.recorded_chunks
            if not target_chunks:
                self.set_status(self.get_idle_status_text())
                return
            audio_float32 = np.concatenate(target_chunks, axis=0).flatten().astype(np.float32) / 32768.0

            duration = len(audio_float32) / RATE
            rms_volume = float(np.sqrt(np.mean(audio_float32 ** 2)))
            if duration < 0.3 or rms_volume < 0.005:
                self.set_status(self.get_idle_status_text())
                return

            segments, _ = self.whisper.transcribe(
                audio_float32,
                language="ja",
                beam_size=5,
                vad_filter=True
            )
            user_text = "".join([seg.text for seg in segments]).strip()

            if not user_text:
                self.set_status("聞き取れません...もう一度！")
                time.sleep(1.5)
                self.set_status(self.get_idle_status_text())
                return

            # 思考フラグを立ててから書き起こしフラグを下ろす（隙間ゼロ排他）
            self.is_thinking = True
            self.is_transcribing = False
            self._send_to_llm(user_text)

        except Exception as e:
            print("Whisper Error:", e)
            self.set_status("音声認識エラーだ...")
            time.sleep(2.0)
            self.set_status(self.get_idle_status_text())
        finally:
            self.is_transcribing = False

    def _send_to_llm(self, user_text):
        """音声入力・テキスト入力共通のLLM送信＆音声再生パイプラインだ"""
        self.is_thinking = True
        self.current_user_text = user_text
        self.current_ai_text = ""
        self.root.after(0, lambda: self.set_textbox_content(self.text_user, user_text))
        self.root.after(0, lambda: self.set_textbox_content(self.text_ai, "..."))
        self.write_obs_subtitle(self.obs_user_sub_path, user_text)
        self.write_obs_subtitle(self.obs_ai_sub_path, "")
        with self._obs_sub_lock:
            self._obs_user_sub_seq += 1
            self._obs_ai_sub_seq += 1
        self.schedule_obs_subtitle_clear("user", OBS_SUBTITLE_USER_CLEAR_SEC)
        self.set_status("EVO8思考中...")

        appended_user = False
        try:
            self.chat_history.append({"role": "user", "content": user_text})
            appended_user = True

            # 会話が3往復を超えたら（system + 過去3往復 + 今回のuser = 8個超、つまり10個目で）
            # 直近1往復 + 今回のuser（計4個）へ一気に間引き、軽さとKVキャッシュを両立する！
            if len(self.chat_history) > 8:
                self.chat_history = [self.chat_history[0]] + self.chat_history[-3:]

            payload = {
                "messages": self.chat_history,
                "temperature": LM_TEMPERATURE,
                "max_tokens": LM_MAX_TOKENS,
                "top_k": LM_TOP_K,
                "repeat_penalty": LM_REPEAT_PENALTY,
                "top_p": LM_TOP_P,
                "min_p": LM_MIN_P,
                "stop": ["<turn|>", ">>>"],
                "stream": False
            }

            
            # フォーマット揺らぎ(400)と英語暴走を最大2回まで自動リトライで吸収する
            res = None
            ai_reply = ""
            for attempt in range(3):
                res = requests.post(LM_STUDIO_URL, json=payload, timeout=60)
                if not res.ok:
                    if res.status_code == 400 and "format" in res.text and attempt < 2:
                        print(f"[Retry {attempt + 1}/2] 出力フォーマット揺らぎのため自動再送信...")
                        continue
                    break

                raw_reply = res.json()["choices"][0]["message"]["content"].strip()
                if "</thought>" in raw_reply:
                    raw_reply = raw_reply.split("</thought>")[-1].strip()
                if "<channel|>" in raw_reply:
                    raw_reply = raw_reply.split("<channel|>")[-1].strip()

                # ひらがな・カタカナが1文字もない（＝英語で出力された）場合はリトライする
                if not re.search(r"[ぁ-んァ-ン]", raw_reply) and attempt < 2:
                    print(f"[Retry {attempt + 1}/2] 英語出力を検知したため日本語で再生成...")
                    continue

                ai_reply = raw_reply
                break

            if not res.ok:
                print(f"[LM Studio Error {res.status_code}]: {res.text}")
            res.raise_for_status()

            self.chat_history.append({"role": "assistant", "content": ai_reply})
            self.current_ai_text = ai_reply

            self.is_speaking = True
            self.is_thinking = False
            self.play_voicevox(ai_reply)

        except requests.exceptions.HTTPError as e:
            print("HTTP Error:", e)
            if appended_user and self.chat_history and self.chat_history[-1]["role"] == "user":
                self.chat_history.pop()
            self.is_thinking = False
            if e.response is not None and e.response.status_code == 400:
                self.set_status("400エラー: LM Studioのモデル設定でReasoningをOFFにしてください")
            else:
                self.set_status("通信エラー（LM Studioサーバーを確認してしてください）")
            time.sleep(3.5)
            self.set_status(self.get_idle_status_text())

        except Exception as e:
            print("Error:", e)
            if appended_user and self.chat_history and self.chat_history[-1]["role"] == "user":
                self.chat_history.pop()
            self.is_thinking = False
            self.set_status("通信エラー（LM Studioサーバーを確認してください）")
            time.sleep(2.5)
            self.set_status(self.get_idle_status_text())

            res = requests.post(LM_STUDIO_URL, json=payload, timeout=60)
            if not res.ok:
                print(f"[LM Studio Error {res.status_code}]: {res.text}")
            res.raise_for_status()

            ai_reply = res.json()["choices"][0]["message"]["content"].strip()

            if "</thought>" in ai_reply:
                ai_reply = ai_reply.split("</thought>")[-1].strip()
            if "<channel|>" in ai_reply:
                ai_reply = ai_reply.split("<channel|>")[-1].strip()

            self.chat_history.append({"role": "assistant", "content": ai_reply})
            self.current_ai_text = ai_reply

            self.is_speaking = True
            self.is_thinking = False
            self.play_voicevox(ai_reply)

        except Exception as e:
            print("Error:", e)
            # エラー時は未完了の user メッセージを取り消してロール崩壊を防ぐ
            if appended_user and self.chat_history and self.chat_history[-1]["role"] == "user":
                self.chat_history.pop()
            self.is_thinking = False
            self.set_status("通信エラー（LM Studioサーバーを確認してください）")
            time.sleep(2.5)
            self.set_status(self.get_idle_status_text())

    def play_voicevox(self, reply_text):
        self.is_speaking = True
        self.set_status("Speaking...")

        clean_tts_text = reply_text.replace("\n", " ").replace("……", "、").strip()

        def trigger_subtitles():
            self.set_textbox_content(self.text_ai, reply_text)

        try:
            query_res = requests.post(
                f"{VOICEVOX_URL}/audio_query",
                params={"text": clean_tts_text, "speaker": VOICEVOX_SPEAKER},
                timeout=10
            )
            query_res.raise_for_status()
            query_data = query_res.json()
            query_data["speedScale"] = 0.95

            synth_res = requests.post(
                f"{VOICEVOX_URL}/synthesis",
                params={"speaker": VOICEVOX_SPEAKER},
                json=query_data,
                timeout=90
            )
            synth_res.raise_for_status()
            wav_bytes = synth_res.content

            try:
                data, samplerate = sf.read(io.BytesIO(wav_bytes))
                if data.ndim > 1:
                    data = data.mean(axis=1)
                self.audio_data = data
                self.audio_samplerate = samplerate
                self.audio_start_time = time.time()
            except Exception:
                self.audio_data = None

            pygame.mixer.music.load(io.BytesIO(wav_bytes))
            pygame.mixer.music.play()
            self.write_obs_subtitle(self.obs_ai_sub_path, reply_text)
            with self._obs_sub_lock:
                self._obs_ai_sub_seq += 1
            self.root.after(0, trigger_subtitles)

            while pygame.mixer.music.get_busy():
                time.sleep(0.05)
            pygame.mixer.music.stop()
            pygame.mixer.music.unload()
            self.audio_data = None

        except Exception as e:
            print("VOICEVOX未起動またはエラー（字幕のみ表示する）:", e)
            self.write_obs_subtitle(self.obs_ai_sub_path, reply_text)
            with self._obs_sub_lock:
                self._obs_ai_sub_seq += 1
            self.root.after(0, trigger_subtitles)
            time.sleep(1.5)

        self.is_speaking = False
        self.schedule_obs_subtitle_clear("ai", OBS_SUBTITLE_AI_CLEAR_SEC)
        self.set_status(self.get_idle_status_text())

    def update_animation(self):
        w = self.root.winfo_width()
        center_x = w // 2 if w > 50 else 325
        y_offset = 0

        if getattr(self, 'audio_data', None) is not None:
            elapsed = time.time() - self.audio_start_time
            idx = int(elapsed * self.audio_samplerate)
            window = int(self.audio_samplerate * 0.05)

            volume = 0.0
            if idx + window < len(self.audio_data):
                chunk = self.audio_data[idx: idx + window]
                if len(chunk) > 0:
                    volume = float(np.sqrt(np.mean(chunk ** 2)))

            if volume < 0.02:
                current_img = self.img_mouths[0]
                y_offset = 0
            elif volume < 0.07:
                current_img = self.img_mouths[1]
                y_offset = 0
            elif volume < 0.15:
                current_img = self.img_mouths[2]
                y_offset = 0
            else:
                current_img = self.img_mouths[3]
                y_offset = 0

            self.canvas.itemconfig(self.char_sprite, image=current_img)
        else:
            self.canvas.itemconfig(self.char_sprite, image=self.img_mouths[0])
            y_offset = 0
            self.animate_tick = 0

        self.canvas.coords(self.char_sprite, center_x, 220 + y_offset)
        self.root.after(50, self.update_animation)


if __name__ == "__main__":
    root = tk.Tk()
    app = StellaCompanionApp(root)
    root.mainloop()
