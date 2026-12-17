"""Zero-dependency native Windows tray icon for Strata RDNA3.

Only uses ctypes + the Win32 API (user32 / shell32 / kernel32).  All API
prototypes are declared with 64-bit-safe argtypes/restype.  Import is safe on
non-Windows platforms (the class simply refuses to start).
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from ctypes import wintypes
from pathlib import Path
from typing import Callable, Optional

__all__ = ["TrayIcon"]

if os.name == "nt":
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    LRESULT = ctypes.c_ssize_t
    WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

    class WNDCLASSEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.UINT),
            ("style", wintypes.UINT),
            ("lpfnWndProc", WNDPROC),
            ("cbClsExtra", ctypes.c_int),
            ("cbWndExtra", ctypes.c_int),
            ("hInstance", wintypes.HINSTANCE),
            ("hIcon", wintypes.HICON),
            ("hCursor", wintypes.HANDLE),
            ("hbrBackground", wintypes.HBRUSH),
            ("lpszMenuName", wintypes.LPCWSTR),
            ("lpszClassName", wintypes.LPCWSTR),
            ("hIconSm", wintypes.HICON),
        ]

    class GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    class NOTIFYICONDATAW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("hWnd", wintypes.HWND),
            ("uID", wintypes.UINT),
            ("uFlags", wintypes.UINT),
            ("uCallbackMessage", wintypes.UINT),
            ("hIcon", wintypes.HICON),
            ("szTip", wintypes.WCHAR * 128),
            ("dwState", wintypes.DWORD),
            ("dwStateMask", wintypes.DWORD),
            ("szInfo", wintypes.WCHAR * 256),
            ("uVersion", wintypes.UINT),
            ("szInfoTitle", wintypes.WCHAR * 64),
            ("dwInfoFlags", wintypes.DWORD),
            ("guidItem", GUID),
            ("hBalloonIcon", wintypes.HICON),
        ]

    class POINT(ctypes.Structure):
        _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]

    # ---- constants -------------------------------------------------------
    WM_NULL = 0x0000
    WM_DESTROY = 0x0002
    WM_TIMER = 0x0113
    WM_CLOSE = 0x0010
    WM_CONTEXTMENU = 0x007B
    WM_LBUTTONDBLCLK = 0x0203
    WM_RBUTTONUP = 0x0205
    WM_RBUTTONDOWN = 0x0204
    WM_LBUTTONUP = 0x0202
    WM_APP = 0x8000
    WM_TRAY_CALLBACK = WM_APP + 1
    WM_TRAY_QUIT = WM_APP + 2

    NIM_ADD = 0x00000000
    NIM_MODIFY = 0x00000001
    NIM_DELETE = 0x00000002
    NIF_MESSAGE = 0x00000001
    NIF_ICON = 0x00000002
    NIF_TIP = 0x00000004

    IMAGE_ICON = 1
    LR_LOADFROMFILE = 0x00000010
    LR_DEFAULTSIZE = 0x00000040
    IDI_APPLICATION = 32512

    MF_STRING = 0x00000000
    MF_SEPARATOR = 0x00000800
    MF_GRAYED = 0x00000001
    MF_DISABLED = 0x00000002
    MF_CHECKED = 0x00000008
    TPM_RIGHTBUTTON = 0x0002
    TPM_RETURNCMD = 0x0100
    TPM_NONOTIFY = 0x0080

    WS_OVERLAPPED = 0x00000000
    WS_POPUP = 0x80000000
    WS_EX_TOOLWINDOW = 0x00000080

    ID_STATUS = 1
    ID_OPEN = 2
    ID_STOP = 3
    ID_LOGS = 4
    ID_EXIT = 5

    TIMER_ID = 1
    TIMER_INTERVAL_MS = 3000
    TOOLTIP_MAX = 120

    # ---- prototypes (64-bit safe) ---------------------------------------
    _kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    _kernel32.GetModuleHandleW.restype = wintypes.HMODULE

    _user32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
    _user32.RegisterClassExW.restype = wintypes.ATOM

    _user32.CreateWindowExW.argtypes = [
        wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
    ]
    _user32.CreateWindowExW.restype = wintypes.HWND

    _user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    _user32.DefWindowProcW.restype = LRESULT

    _user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
    _user32.GetMessageW.restype = ctypes.c_int

    _user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
    _user32.TranslateMessage.restype = wintypes.BOOL

    _user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
    _user32.DispatchMessageW.restype = LRESULT

    _user32.PostQuitMessage.argtypes = [ctypes.c_int]
    _user32.PostQuitMessage.restype = None

    _user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    _user32.PostMessageW.restype = wintypes.BOOL

    _user32.DestroyWindow.argtypes = [wintypes.HWND]
    _user32.DestroyWindow.restype = wintypes.BOOL

    _user32.RegisterWindowMessageW.argtypes = [wintypes.LPCWSTR]
    _user32.RegisterWindowMessageW.restype = wintypes.UINT

    _user32.SetTimer.argtypes = [wintypes.HWND, ctypes.c_size_t, wintypes.UINT, ctypes.c_void_p]
    _user32.SetTimer.restype = ctypes.c_size_t

    _user32.KillTimer.argtypes = [wintypes.HWND, ctypes.c_size_t]
    _user32.KillTimer.restype = wintypes.BOOL

    _user32.LoadImageW.argtypes = [
        wintypes.HINSTANCE, wintypes.LPCWSTR, wintypes.UINT,
        ctypes.c_int, ctypes.c_int, wintypes.UINT,
    ]
    _user32.LoadImageW.restype = wintypes.HANDLE

    _user32.LoadIconW.argtypes = [wintypes.HINSTANCE, ctypes.c_void_p]
    _user32.LoadIconW.restype = wintypes.HICON

    _user32.DestroyIcon.argtypes = [wintypes.HICON]
    _user32.DestroyIcon.restype = wintypes.BOOL

    _user32.GetCursorPos.argtypes = [ctypes.POINTER(POINT)]
    _user32.GetCursorPos.restype = wintypes.BOOL

    _user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    _user32.SetForegroundWindow.restype = wintypes.BOOL

    _user32.CreatePopupMenu.argtypes = []
    _user32.CreatePopupMenu.restype = wintypes.HMENU

    _user32.AppendMenuW.argtypes = [wintypes.HMENU, wintypes.UINT, ctypes.c_size_t, wintypes.LPCWSTR]
    _user32.AppendMenuW.restype = wintypes.BOOL

    _user32.SetMenuDefaultItem.argtypes = [wintypes.HMENU, wintypes.UINT, wintypes.UINT]
    _user32.SetMenuDefaultItem.restype = wintypes.BOOL

    _user32.TrackPopupMenu.argtypes = [
        wintypes.HMENU, wintypes.UINT, ctypes.c_int, ctypes.c_int,
        wintypes.HWND, ctypes.c_void_p,
    ]
    _user32.TrackPopupMenu.restype = wintypes.UINT

    _user32.DestroyMenu.argtypes = [wintypes.HMENU]
    _user32.DestroyMenu.restype = wintypes.BOOL

    _shell32.Shell_NotifyIconW.argtypes = [wintypes.DWORD, ctypes.POINTER(NOTIFYICONDATAW)]
    _shell32.Shell_NotifyIconW.restype = wintypes.BOOL


class TrayIcon:
    """Native Win32 notification-area icon with a tiny popup menu.

    Callbacks:
        on_open()            -- double click or menu item
        on_stop_model()      -- "stop current model" (only when active)
        on_exit()            -- "quit Strata background"
        on_open_logs()       -- optional, opens log directory
        get_status()         -- short Chinese status string for tooltip / menu
        is_model_active()    -- bool, enables the stop item
    """

    def __init__(
        self,
        on_open: Callable[[], None],
        on_stop_model: Callable[[], None],
        on_exit: Callable[[], None],
        get_status: Callable[[], str],
        is_model_active: Callable[[], bool],
        on_open_logs: Optional[Callable[[], None]] = None,
        icon_path: Optional[str | Path] = None,
    ) -> None:
        self.on_open = on_open
        self.on_stop_model = on_stop_model
        self.on_exit = on_exit
        self.get_status = get_status
        self.is_model_active = is_model_active
        self.on_open_logs = on_open_logs
        self.icon_path = Path(icon_path) if icon_path else (Path(__file__).resolve().parent / "strata.ico")

        self._thread: Optional[threading.Thread] = None
        self._ready = threading.Event()
        self._lock = threading.Lock()
        self._stopping = False
        self._hwnd: Optional[int] = None
        self._hicon: Optional[int] = None
        self._own_icon = False
        self._nid: Optional["NOTIFYICONDATAW"] = None
        self._wndproc = None
        self._wc = None
        self._class_atom = 0
        self._taskbar_created_msg = 0
        self._added = False
        self._last_error: Optional[str] = None
        self._running = False

    # ---- public API ------------------------------------------------------
    @property
    def running(self) -> bool:
        return bool(self._thread is not None and self._thread.is_alive())

    @property
    def added(self) -> bool:
        return self._added

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def start(self) -> bool:
        """Start the tray message loop on a dedicated daemon thread."""
        if os.name != "nt":
            self._last_error = "Windows only"
            return False
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return True
            self._stopping = False
            self._ready.clear()
            self._last_error = None
            self._added = False
            self._running = False
            self._thread = threading.Thread(target=self._run, name="StrataTray", daemon=True)
            self._thread.start()
        self._ready.wait(timeout=5.0)
        return self._running

    def stop(self) -> None:
        """Remove the icon and terminate the message loop."""
        if os.name != "nt":
            return
        with self._lock:
            self._stopping = True
            hwnd = self._hwnd
            nid = self._nid
            thread = self._thread
            if hwnd and nid is not None:
                try:
                    _shell32.Shell_NotifyIconW(NIM_DELETE, ctypes.byref(nid))
                except Exception:
                    pass
                self._added = False
            if hwnd:
                try:
                    _user32.PostMessageW(hwnd, WM_TRAY_QUIT, 0, 0)
                except Exception:
                    pass
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=3.0)
        with self._lock:
            self._thread = None
            self._hwnd = None
            self._nid = None
            self._running = False
            self._added = False
            icon = self._hicon
            own = self._own_icon
            self._hicon = None
            self._own_icon = False
        if icon and own:
            try:
                _user32.DestroyIcon(icon)
            except Exception:
                pass

    # ---- helpers ---------------------------------------------------------
    def _safe_status(self) -> str:
        try:
            text = str(self.get_status() or "")
        except Exception:
            text = ""
        return text

    def _safe_active(self) -> bool:
        try:
            return bool(self.is_model_active())
        except Exception:
            return False

    @staticmethod
    def _menu_text(text: str) -> str:
        return text.replace("&", "&&")

    def _spawn(self, fn: Callable[[], None], *, after: Optional[Callable[[], None]] = None) -> None:
        def runner() -> None:
            try:
                fn()
            except Exception:
                pass
            finally:
                if after is not None:
                    try:
                        after()
                    except Exception:
                        pass

        threading.Thread(target=runner, daemon=True).start()

    def _load_icon(self) -> int:
        if self.icon_path and self.icon_path.is_file():
            hicon = _user32.LoadImageW(
                None,
                str(self.icon_path),
                IMAGE_ICON,
                0,
                0,
                LR_LOADFROMFILE | LR_DEFAULTSIZE,
            )
            if hicon:
                self._own_icon = True
                return int(hicon)
        self._own_icon = False
        hicon = _user32.LoadIconW(None, ctypes.c_void_p(IDI_APPLICATION))
        return int(hicon) if hicon else 0

    def _make_nid(self, hwnd: int, hicon: int) -> "NOTIFYICONDATAW":
        nid = NOTIFYICONDATAW()
        nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
        nid.hWnd = hwnd
        nid.uID = 1
        nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP
        nid.uCallbackMessage = WM_TRAY_CALLBACK
        nid.hIcon = hicon
        self._set_tip(nid)
        return nid

    def _set_tip(self, nid: "NOTIFYICONDATAW") -> None:
        tip = self._safe_status().strip() or "Strata RDNA3"
        if len(tip) > TOOLTIP_MAX:
            tip = tip[: TOOLTIP_MAX - 1] + "…"
        if len(tip) > 127:
            tip = tip[:127]
        nid.szTip = tip

    def _add_icon(self) -> bool:
        if self._hwnd is None or self._nid is None:
            return False
        self._set_tip(self._nid)
        ok = bool(_shell32.Shell_NotifyIconW(NIM_ADD, ctypes.byref(self._nid)))
        if not ok:
            # Explorer may still be starting; retry once with NIM_MODIFY fallback
            ok = bool(_shell32.Shell_NotifyIconW(NIM_MODIFY, ctypes.byref(self._nid)))
        self._added = ok
        return ok

    def _modify_tip(self) -> None:
        if self._hwnd is None or self._nid is None:
            return
        self._set_tip(self._nid)
        self._nid.uFlags = NIF_TIP
        try:
            _shell32.Shell_NotifyIconW(NIM_MODIFY, ctypes.byref(self._nid))
        finally:
            self._nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP

    def _show_menu(self) -> None:
        hwnd = self._hwnd
        if not hwnd:
            return
        menu = _user32.CreatePopupMenu()
        if not menu:
            return
        try:
            status = self._safe_status().strip() or "Strata · 未加载模型"
            _user32.AppendMenuW(
                menu,
                MF_STRING | MF_GRAYED | MF_DISABLED,
                ID_STATUS,
                self._menu_text(status),
            )
            _user32.AppendMenuW(menu, MF_SEPARATOR, 0, None)
            _user32.AppendMenuW(menu, MF_STRING, ID_OPEN, "打开 Web 控制台")

            stop_flags = MF_STRING if self._safe_active() else (MF_STRING | MF_GRAYED)
            _user32.AppendMenuW(menu, stop_flags, ID_STOP, "停止当前模型（释放显存）")
            _user32.AppendMenuW(menu, MF_STRING, ID_LOGS, "打开日志目录")
            _user32.AppendMenuW(menu, MF_SEPARATOR, 0, None)
            _user32.AppendMenuW(menu, MF_STRING, ID_EXIT, "退出 Strata 后台")
            _user32.SetMenuDefaultItem(menu, ID_OPEN, 0)

            pt = POINT()
            if not _user32.GetCursorPos(ctypes.byref(pt)):
                pt.x = 0
                pt.y = 0
            # Required so clicking elsewhere dismisses the menu reliably.
            _user32.SetForegroundWindow(hwnd)
            cmd = _user32.TrackPopupMenu(
                menu,
                TPM_RIGHTBUTTON | TPM_RETURNCMD | TPM_NONOTIFY,
                pt.x,
                pt.y,
                hwnd,
                None,
            )
            _user32.PostMessageW(hwnd, WM_NULL, 0, 0)
        finally:
            _user32.DestroyMenu(menu)

        if cmd == ID_OPEN:
            self._spawn(self.on_open)
        elif cmd == ID_STOP:
            if self._safe_active():
                self._spawn(self.on_stop_model)
        elif cmd == ID_LOGS:
            if self.on_open_logs is not None:
                self._spawn(self.on_open_logs)
        elif cmd == ID_EXIT:
            self._spawn(self.on_exit, after=self.stop)

    def _handle_message(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
        try:
            if self._taskbar_created_msg and msg == self._taskbar_created_msg:
                self._add_icon()
                return 0
            if msg == WM_TRAY_CALLBACK:
                event = lparam & 0xFFFF
                if event == WM_LBUTTONDBLCLK:
                    self._spawn(self.on_open)
                elif event in (WM_RBUTTONUP, WM_CONTEXTMENU):
                    self._show_menu()
                return 0
            if msg == WM_TIMER and wparam == TIMER_ID:
                self._modify_tip()
                return 0
            if msg == WM_TRAY_QUIT or msg == WM_CLOSE:
                _user32.KillTimer(hwnd, TIMER_ID)
                if self._nid is not None:
                    try:
                        _shell32.Shell_NotifyIconW(NIM_DELETE, ctypes.byref(self._nid))
                    except Exception:
                        pass
                self._added = False
                _user32.DestroyWindow(hwnd)
                return 0
            if msg == WM_DESTROY:
                _user32.PostQuitMessage(0)
                return 0
        except Exception as exc:
            self._last_error = repr(exc)
            return 0
        return int(_user32.DefWindowProcW(hwnd, msg, wparam, lparam))

    # ---- thread entry ----------------------------------------------------
    def _run(self) -> None:
        hwnd = None
        try:
            hinst = _kernel32.GetModuleHandleW(None)
            self._taskbar_created_msg = int(_user32.RegisterWindowMessageW("TaskbarCreated"))

            self._wndproc = WNDPROC(self._window_proc)
            wc = WNDCLASSEXW()
            wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
            wc.style = 0
            wc.lpfnWndProc = self._wndproc
            wc.hInstance = hinst
            wc.lpszClassName = "StrataTrayIconWindow"
            self._wc = wc

            atom = _user32.RegisterClassExW(ctypes.byref(wc))
            if not atom:
                err = ctypes.get_last_error()
                # ERROR_CLASS_ALREADY_EXISTS (1410): reuse existing class
                if err != 1410:
                    self._last_error = f"RegisterClassExW failed: {err}"
                    return
            self._class_atom = atom

            hwnd = _user32.CreateWindowExW(
                0,
                "StrataTrayIconWindow",
                "StrataTrayIcon",
                WS_OVERLAPPED,
                0,
                0,
                0,
                0,
                None,
                None,
                hinst,
                None,
            )
            if not hwnd:
                self._last_error = f"CreateWindowExW failed: {ctypes.get_last_error()}"
                return

            hicon = self._load_icon()
            self._hicon = hicon or None
            nid = self._make_nid(hwnd, hicon)
            self._nid = nid
            self._hwnd = int(hwnd)
            self._add_icon()

            _user32.SetTimer(hwnd, TIMER_ID, TIMER_INTERVAL_MS, None)
            self._running = True
            self._ready.set()

            msg = wintypes.MSG()
            while True:
                ret = _user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if ret <= 0:
                    break
                _user32.TranslateMessage(ctypes.byref(msg))
                _user32.DispatchMessageW(ctypes.byref(msg))
        except Exception as exc:
            self._last_error = repr(exc)
        finally:
            self._running = False
            self._ready.set()
            if self._nid is not None and hwnd:
                try:
                    _shell32.Shell_NotifyIconW(NIM_DELETE, ctypes.byref(self._nid))
                except Exception:
                    pass
            self._added = False
            if hwnd:
                try:
                    _user32.DestroyWindow(hwnd)
                except Exception:
                    pass
            self._hwnd = None

    def _window_proc(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
        return self._handle_message(hwnd, msg, wparam, lparam)


if __name__ == "__main__":
    # Tiny manual smoke test (never run automatically at import time).
    import time

    def _status() -> str:
        return "Strata · 测试模式"

    tray = TrayIcon(
        on_open=lambda: print("open"),
        on_stop_model=lambda: print("stop"),
        on_exit=lambda: print("exit"),
        get_status=_status,
        is_model_active=lambda: False,
        on_open_logs=lambda: print("logs"),
    )
    ok = tray.start()
    print("started:", ok, "added:", tray.added, "err:", tray.last_error)
    time.sleep(2.0)
    tray.stop()
    print("stopped, running:", tray.running)
    sys.exit(0 if ok and tray.last_error is None else 1)
