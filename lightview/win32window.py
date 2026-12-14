"""
A small Windows window with an OpenGL context, written on ctypes, offering the
part of the GLFW API the viewer uses (same names), so the packed program needs no
GLFW DLL and no Visual C++ 2013 runtime (about 0.5 MB).

One window per process; its events are read on the thread that made it.
Keys are Windows virtual-key codes (KEY_F == ord('F') and so on).
The window never takes the foreground by itself (his rule: no program of ours pulls a
window to the front); `focus_window` only restores it from the taskbar.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes

user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
opengl32 = ctypes.WinDLL("opengl32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

LRESULT = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)


class WNDCLASSEXW(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.UINT), ("style", wintypes.UINT), ("lpfnWndProc", WNDPROC),
                ("cbClsExtra", ctypes.c_int), ("cbWndExtra", ctypes.c_int), ("hInstance", wintypes.HINSTANCE),
                ("hIcon", wintypes.HICON), ("hCursor", wintypes.HANDLE), ("hbrBackground", wintypes.HBRUSH),
                ("lpszMenuName", wintypes.LPCWSTR), ("lpszClassName", wintypes.LPCWSTR), ("hIconSm", wintypes.HICON)]


class PIXELFORMATDESCRIPTOR(ctypes.Structure):
    _fields_ = [("nSize", wintypes.WORD), ("nVersion", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                ("iPixelType", wintypes.BYTE), ("cColorBits", wintypes.BYTE), ("cRedBits", wintypes.BYTE),
                ("cRedShift", wintypes.BYTE), ("cGreenBits", wintypes.BYTE), ("cGreenShift", wintypes.BYTE),
                ("cBlueBits", wintypes.BYTE), ("cBlueShift", wintypes.BYTE), ("cAlphaBits", wintypes.BYTE),
                ("cAlphaShift", wintypes.BYTE), ("cAccumBits", wintypes.BYTE), ("cAccumRedBits", wintypes.BYTE),
                ("cAccumGreenBits", wintypes.BYTE), ("cAccumBlueBits", wintypes.BYTE),
                ("cAccumAlphaBits", wintypes.BYTE), ("cDepthBits", wintypes.BYTE), ("cStencilBits", wintypes.BYTE),
                ("cAuxBuffers", wintypes.BYTE), ("iLayerType", wintypes.BYTE), ("bReserved", wintypes.BYTE),
                ("dwLayerMask", wintypes.DWORD), ("dwVisibleMask", wintypes.DWORD),
                ("dwDamageMask", wintypes.DWORD)]


class PAINTSTRUCT(ctypes.Structure):
    _fields_ = [("hdc", wintypes.HDC), ("fErase", wintypes.BOOL), ("rcPaint", wintypes.RECT),
                ("fRestore", wintypes.BOOL), ("fIncUpdate", wintypes.BOOL), ("rgbReserved", ctypes.c_byte * 32)]


def _sig(dll, name, res, *args):
    f = getattr(dll, name)
    f.restype = res
    f.argtypes = list(args)
    return f


_sig(user32, "RegisterClassExW", wintypes.ATOM, ctypes.POINTER(WNDCLASSEXW))
_sig(user32, "UnregisterClassW", wintypes.BOOL, wintypes.LPCWSTR, wintypes.HINSTANCE)
_sig(user32, "CreateWindowExW", wintypes.HWND, wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR,
     wintypes.DWORD, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.HWND, wintypes.HMENU,
     wintypes.HINSTANCE, wintypes.LPVOID)
_sig(user32, "DefWindowProcW", LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
_sig(user32, "DestroyWindow", wintypes.BOOL, wintypes.HWND)
_sig(user32, "ShowWindow", wintypes.BOOL, wintypes.HWND, ctypes.c_int)
_sig(user32, "GetDC", wintypes.HDC, wintypes.HWND)
_sig(user32, "ReleaseDC", ctypes.c_int, wintypes.HWND, wintypes.HDC)
_sig(user32, "GetClientRect", wintypes.BOOL, wintypes.HWND, ctypes.POINTER(wintypes.RECT))
_sig(user32, "PeekMessageW", wintypes.BOOL, ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT,
     wintypes.UINT, wintypes.UINT)
_sig(user32, "TranslateMessage", wintypes.BOOL, ctypes.POINTER(wintypes.MSG))
_sig(user32, "DispatchMessageW", LRESULT, ctypes.POINTER(wintypes.MSG))
_sig(user32, "MsgWaitForMultipleObjects", wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.BOOL,
     wintypes.DWORD, wintypes.DWORD)
_sig(user32, "PostMessageW", wintypes.BOOL, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
_sig(user32, "SetWindowTextW", wintypes.BOOL, wintypes.HWND, wintypes.LPCWSTR)
_sig(user32, "LoadCursorW", wintypes.HANDLE, wintypes.HINSTANCE, wintypes.LPVOID)
_sig(user32, "SetCapture", wintypes.HWND, wintypes.HWND)
_sig(user32, "ReleaseCapture", wintypes.BOOL)
_sig(user32, "GetKeyState", ctypes.c_short, ctypes.c_int)
_sig(user32, "BeginPaint", wintypes.HDC, wintypes.HWND, ctypes.POINTER(PAINTSTRUCT))
_sig(user32, "EndPaint", wintypes.BOOL, wintypes.HWND, ctypes.POINTER(PAINTSTRUCT))
_sig(user32, "IsIconic", wintypes.BOOL, wintypes.HWND)
_sig(gdi32, "ChoosePixelFormat", ctypes.c_int, wintypes.HDC, ctypes.POINTER(PIXELFORMATDESCRIPTOR))
_sig(gdi32, "SetPixelFormat", wintypes.BOOL, wintypes.HDC, ctypes.c_int, ctypes.POINTER(PIXELFORMATDESCRIPTOR))
_sig(gdi32, "SwapBuffers", wintypes.BOOL, wintypes.HDC)
HGLRC = ctypes.c_void_p
_sig(opengl32, "wglCreateContext", HGLRC, wintypes.HDC)
_sig(opengl32, "wglMakeCurrent", wintypes.BOOL, wintypes.HDC, HGLRC)
_sig(opengl32, "wglDeleteContext", wintypes.BOOL, HGLRC)
_sig(opengl32, "wglGetProcAddress", ctypes.c_void_p, ctypes.c_char_p)
_sig(kernel32, "GetModuleHandleW", wintypes.HMODULE, wintypes.LPCWSTR)

# GLFW-compatible names used by the viewer
CONTEXT_VERSION_MAJOR, CONTEXT_VERSION_MINOR, OPENGL_PROFILE, OPENGL_CORE_PROFILE = 1, 2, 3, 4
OPENGL_FORWARD_COMPAT, SAMPLES, VISIBLE = 5, 6, 7
RELEASE, PRESS, REPEAT = 0, 1, 2
MOUSE_BUTTON_LEFT, MOUSE_BUTTON_RIGHT, MOUSE_BUTTON_MIDDLE = 0, 1, 2
MOUSE_BUTTON_4, MOUSE_BUTTON_5 = 3, 4             # back / forward (GLFW's numbering)
MOD_SHIFT, MOD_CONTROL, MOD_ALT = 1, 2, 4
KEY_TAB, KEY_ESCAPE, KEY_PAGE_UP, KEY_PAGE_DOWN = 0x09, 0x1B, 0x21, 0x22
KEY_UP, KEY_DOWN = 0x26, 0x28
KEY_F1, KEY_F5, KEY_F12 = 0x70, 0x74, 0x7B
KEY_EQUAL, KEY_MINUS, KEY_KP_ADD, KEY_KP_SUBTRACT = 0xBB, 0xBD, 0x6B, 0x6D
KEY_LEFT_BRACKET, KEY_RIGHT_BRACKET = 0xDB, 0xDD
KEY_COMMA, KEY_PERIOD = 0xBC, 0xBE
for _c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789":
    globals()["KEY_" + _c] = ord(_c)

WM_SIZE, WM_PAINT, WM_CLOSE, WM_ERASEBKGND = 0x0005, 0x000F, 0x0010, 0x0014
WM_KEYDOWN, WM_KEYUP, WM_SYSKEYDOWN, WM_SYSKEYUP = 0x0100, 0x0101, 0x0104, 0x0105
WM_MOUSEMOVE, WM_LBUTTONDOWN, WM_LBUTTONUP = 0x0200, 0x0201, 0x0202
WM_RBUTTONDOWN, WM_RBUTTONUP, WM_MBUTTONDOWN, WM_MBUTTONUP, WM_MOUSEWHEEL = 0x0204, 0x0205, 0x0207, 0x0208, 0x020A
WM_XBUTTONDOWN, WM_XBUTTONUP = 0x020B, 0x020C
WM_CAPTURECHANGED = 0x0215
VK_MENU, VK_F10 = 0x12, 0x79
WM_NULL = 0x0000
PM_REMOVE = 0x0001
QS_ALLINPUT = 0x04FF
WS_OVERLAPPEDWINDOW = 0x00CF0000
CW_USEDEFAULT = -0x80000000
CS_OWNDC, CS_HREDRAW, CS_VREDRAW = 0x0020, 0x0002, 0x0001
SW_SHOW, SW_RESTORE = 5, 9
PFD_DRAW_TO_WINDOW, PFD_SUPPORT_OPENGL, PFD_DOUBLEBUFFER = 0x4, 0x20, 0x1

_hints = {}
_win = None


class _Window:
    def __init__(self, width, height, title, visible):
        self.should_close = False
        self.callbacks = {}
        self.held = set()                                 # mouse buttons down (the capture ends with the last)
        self._proc = WNDPROC(self._wndproc)           # kept alive with the window
        self.hinst = kernel32.GetModuleHandleW(None)
        self.cls = "LightPlacerViewerWindow"
        wc = WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
        wc.style = CS_OWNDC | CS_HREDRAW | CS_VREDRAW
        wc.lpfnWndProc = self._proc
        wc.hInstance = self.hinst
        wc.hCursor = user32.LoadCursorW(None, ctypes.c_void_p(32512))     # IDC_ARROW
        wc.lpszClassName = self.cls
        if not user32.RegisterClassExW(ctypes.byref(wc)):
            raise OSError("RegisterClassExW failed (%d)" % ctypes.get_last_error())
        self.hwnd = user32.CreateWindowExW(0, self.cls, title, WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT,
                                           width, height, None, None, self.hinst, None)
        if not self.hwnd:
            raise OSError("CreateWindowExW failed (%d)" % ctypes.get_last_error())
        self.hdc = user32.GetDC(self.hwnd)
        pfd = PIXELFORMATDESCRIPTOR()
        pfd.nSize = ctypes.sizeof(PIXELFORMATDESCRIPTOR)
        pfd.nVersion = 1
        pfd.dwFlags = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER
        pfd.cColorBits, pfd.cAlphaBits, pfd.cDepthBits, pfd.cStencilBits = 32, 8, 24, 8
        fmt = gdi32.ChoosePixelFormat(self.hdc, ctypes.byref(pfd))
        if not fmt or not gdi32.SetPixelFormat(self.hdc, fmt, ctypes.byref(pfd)):
            raise OSError("no OpenGL pixel format for the window")
        self.hglrc = opengl32.wglCreateContext(self.hdc)
        if not self.hglrc:
            raise OSError("wglCreateContext failed (%d)" % ctypes.get_last_error())
        if visible:
            user32.ShowWindow(self.hwnd, SW_SHOW)

    def _mods(self):
        m = 0
        if user32.GetKeyState(0x10) & 0x8000:
            m |= MOD_SHIFT
        if user32.GetKeyState(0x11) & 0x8000:
            m |= MOD_CONTROL
        if user32.GetKeyState(0x12) & 0x8000:
            m |= MOD_ALT
        return m

    def _cb(self, name, *args):
        f = self.callbacks.get(name)
        if f is not None:
            f(self, *args)

    def _wndproc(self, hwnd, msg, wparam, lparam):
        try:
            if msg == WM_MOUSEMOVE:
                x = ctypes.c_short(lparam & 0xFFFF).value
                y = ctypes.c_short((lparam >> 16) & 0xFFFF).value
                self._cb("cursor", float(x), float(y))
                return 0
            if msg in (WM_LBUTTONDOWN, WM_RBUTTONDOWN, WM_MBUTTONDOWN, WM_XBUTTONDOWN):
                user32.SetCapture(hwnd)
                if msg == WM_XBUTTONDOWN:
                    b = MOUSE_BUTTON_4 if (wparam >> 16) & 0xFFFF == 1 else MOUSE_BUTTON_5
                else:
                    b = {WM_LBUTTONDOWN: 0, WM_RBUTTONDOWN: 1, WM_MBUTTONDOWN: 2}[msg]
                self.held.add(b)
                self._cb("button", b, PRESS, self._mods())
                return 1 if msg == WM_XBUTTONDOWN else 0
            if msg in (WM_LBUTTONUP, WM_RBUTTONUP, WM_MBUTTONUP, WM_XBUTTONUP):
                if msg == WM_XBUTTONUP:
                    b = MOUSE_BUTTON_4 if (wparam >> 16) & 0xFFFF == 1 else MOUSE_BUTTON_5
                else:
                    b = {WM_LBUTTONUP: 0, WM_RBUTTONUP: 1, WM_MBUTTONUP: 2}[msg]
                self.held.discard(b)
                if not self.held:                     # another button still dragging keeps the capture
                    user32.ReleaseCapture()
                self._cb("button", b, RELEASE, self._mods())
                return 1 if msg == WM_XBUTTONUP else 0
            if msg == WM_CAPTURECHANGED:
                # the capture was taken away (Alt+Tab, a system box): the buttons' releases will
                # never come here, so every held button is released now and no drag sticks
                for b in sorted(self.held):
                    self._cb("button", b, RELEASE, self._mods())
                self.held.clear()
                return 0
            if msg == WM_MOUSEWHEEL:
                delta = ctypes.c_short((wparam >> 16) & 0xFFFF).value
                self._cb("scroll", 0.0, delta / 120.0)
                return 0
            if msg in (WM_KEYDOWN, WM_SYSKEYDOWN):
                action = REPEAT if lparam & (1 << 30) else PRESS
                self._cb("key", int(wparam), (lparam >> 16) & 0xFF, action, self._mods())
                if int(wparam) in (VK_MENU, VK_F10):
                    return 0                  # Alt is a mouse modifier here: no window-menu mode
            elif msg in (WM_KEYUP, WM_SYSKEYUP):
                self._cb("key", int(wparam), (lparam >> 16) & 0xFF, RELEASE, self._mods())
                if int(wparam) in (VK_MENU, VK_F10):
                    return 0
            elif msg == WM_SIZE:
                self._cb("size", lparam & 0xFFFF, (lparam >> 16) & 0xFFFF)
                return 0
            elif msg == WM_ERASEBKGND:
                return 1
            elif msg == WM_PAINT:
                ps = PAINTSTRUCT()
                user32.BeginPaint(hwnd, ctypes.byref(ps))
                user32.EndPaint(hwnd, ctypes.byref(ps))
                self._cb("refresh")
                return 0
            elif msg == WM_CLOSE:
                self.should_close = True
                return 0
        except Exception:          # a callback error must not unwind through Windows
            import traceback
            traceback.print_exc()
        return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

    def close(self):
        opengl32.wglMakeCurrent(None, None)
        if self.hglrc:
            opengl32.wglDeleteContext(self.hglrc)
            self.hglrc = None
        if self.hwnd:
            user32.ReleaseDC(self.hwnd, self.hdc)
            user32.DestroyWindow(self.hwnd)
            self.hwnd = None
            user32.UnregisterClassW(self.cls, self.hinst)


def _dpi_aware():
    try:
        user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
        user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):      # per monitor v2
            return
    except AttributeError:
        pass
    try:
        user32.SetProcessDPIAware()
    except AttributeError:
        pass


# --------------------------------------------------------------- GLFW-style API

def init():
    _dpi_aware()
    return True


def window_hint(key, value):
    _hints[key] = value


def create_window(width, height, title, monitor=None, share=None):
    global _win
    _win = _Window(width, height, title, _hints.get(VISIBLE, True))
    return _win


def make_context_current(win):
    if not opengl32.wglMakeCurrent(win.hdc, win.hglrc):
        raise OSError("wglMakeCurrent failed (%d)" % ctypes.get_last_error())


def swap_interval(n):
    addr = opengl32.wglGetProcAddress(b"wglSwapIntervalEXT")
    if addr:
        ctypes.WINFUNCTYPE(wintypes.BOOL, ctypes.c_int)(addr)(int(n))


def set_cursor_pos_callback(win, f):
    win.callbacks["cursor"] = f


def set_mouse_button_callback(win, f):
    win.callbacks["button"] = f


def set_scroll_callback(win, f):
    win.callbacks["scroll"] = f


def set_key_callback(win, f):
    win.callbacks["key"] = f


def set_framebuffer_size_callback(win, f):
    win.callbacks["size"] = f


def set_window_refresh_callback(win, f):
    win.callbacks["refresh"] = f


def _pump():
    msg = wintypes.MSG()
    while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
        user32.TranslateMessage(ctypes.byref(msg))
        user32.DispatchMessageW(ctypes.byref(msg))


def poll_events():
    _pump()


def wait_events_timeout(seconds):
    user32.MsgWaitForMultipleObjects(0, None, False, max(0, int(seconds * 1000)), QS_ALLINPUT)
    _pump()


def post_empty_event():
    if _win is not None and _win.hwnd:
        user32.PostMessageW(_win.hwnd, WM_NULL, 0, 0)


def window_should_close(win):
    return win.should_close


def swap_buffers(win):
    gdi32.SwapBuffers(win.hdc)


def get_window_size(win):
    r = wintypes.RECT()
    user32.GetClientRect(win.hwnd, ctypes.byref(r))
    return r.right - r.left, r.bottom - r.top


def get_framebuffer_size(win):
    if user32.IsIconic(win.hwnd):
        return 0, 0
    return get_window_size(win)


def set_window_title(win, title):
    user32.SetWindowTextW(win.hwnd, title)


def restore_window(win):
    user32.ShowWindow(win.hwnd, SW_RESTORE)


def show_window(win):
    user32.ShowWindow(win.hwnd, SW_SHOW)


def hide_window(win):
    user32.ShowWindow(win.hwnd, 0)       # SW_HIDE


def set_window_should_close(win, value):
    win.should_close = bool(value)


def focus_window(win):
    """Restored and shown only - never pulled to the front."""
    user32.ShowWindow(win.hwnd, SW_SHOW)


def terminate():
    global _win
    if _win is not None:
        _win.close()
        _win = None
