"""Tests for the root-level bootstrap script  <repo>/setup.sh  (DESIGN rev 4, tests T01-T24).

Run:  python3 -m unittest easy.test_setup_root

Hermetic by construction:
  * every run uses a constructed environment: PATH is ONE fixture directory (symlinks to a whitelist of system
    tools plus per-test stubs for uname, sw_vers, python3, uv, brew ...). env, bash and true are deliberately NOT
    on that PATH: the script must use "$BASH", "$PYBIN", /usr/bin/env and /usr/bin/true by absolute path.
  * the host's brew/uv are unreachable; forbidden tools (sudo curl wget pip pip3 git xcode-select npm) are stubs
    that log and exit 99; every run asserts that log stays empty.
  * easy/setup.sh and easy/get_models_standalone.sh are stubs that log their cwd/argv/env to one calls log.
  * the repo path and the bin path contain a space AND an apostrophe so every quoting bug shows up everywhere.
  * everything runs under /bin/bash (3.2 on macOS); the version is printed once so it is in the test output.
"""
import fcntl
import os
import pty
import re
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
SETUP_SRC = os.path.join(REPO_ROOT, "setup.sh")
REAL_EASY_SETUP = os.path.join(HERE, "setup.sh")
BASH = "/bin/bash"
WEIRD_REPO = "Sam's Voice Changer"
WEIRD_BIN = "Sam's bin"
SYSTEM_TOOLS = ["cat", "sed", "grep", "tr", "head", "tail", "dirname", "basename", "mkdir", "rm", "touch", "id",
                "date", "sleep", "ls", "chmod", "sh", "wc", "awk", "cut", "sort", "expr", "readlink", "printf", "tee", "uniq"]
FORBIDDEN = ["sudo", "curl", "wget", "pip", "pip3", "git", "xcode-select", "npm"]
BANNER_START = "bash easy/VoiceChanger.command"
BANNER_ALT = "python3 easy/vc_easy.py run"


def write(path, text, mode=0o755):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(text)
    os.chmod(path, mode)


def read(path):
    try:
        with open(path) as fh:
            return fh.read()
    except FileNotFoundError:
        return ""


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def lock_free(lock_path):
    """True if the flock on lock_path can be taken right now (and is released again)."""
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        fcntl.flock(fd, fcntl.LOCK_UN)
        return True
    finally:
        os.close(fd)


class Fix:
    """One temp tree: repo (with the real setup.sh copied in), stub easy/ scripts, fixture bin, fake HOME."""

    def __init__(self, tmp):
        self.tmp = tmp
        self.repo = os.path.join(tmp, WEIRD_REPO)
        self.bin = os.path.join(tmp, WEIRD_BIN)
        self.home = os.path.join(tmp, "home")
        self.hal = os.path.join(tmp, "hal")
        self.calls = os.path.join(tmp, "calls.log")
        self.forbidden = os.path.join(tmp, "forbidden.log")
        self.lock = os.path.join(self.repo, "easy", ".lock")
        for d in (self.repo, self.bin, self.home, self.hal, os.path.join(tmp, "tmpdir"), os.path.join(self.repo, "easy")):
            os.makedirs(d, exist_ok=True)
        shutil.copy(SETUP_SRC, os.path.join(self.repo, "setup.sh"))
        os.chmod(os.path.join(self.repo, "setup.sh"), 0o755)
        for name in SYSTEM_TOOLS:
            for d in ("/bin", "/usr/bin"):
                src = os.path.join(d, name)
                if os.path.exists(src):
                    os.symlink(src, os.path.join(self.bin, name))
                    break
        for name in FORBIDDEN:
            write(os.path.join(self.bin, name),
                  '#!/bin/sh\necho "%s $*" >> "$VC_TEST_FORBIDDEN"\nexit 99\n' % name)
        write(os.path.join(self.bin, "uname"),
              '#!/bin/sh\ncase "$1" in -s) echo "${FAKE_UNAME_S:-Darwin}";; -m) echo "${FAKE_UNAME_M:-arm64}";; '
              '*) echo "${FAKE_UNAME_S:-Darwin}";; esac\n')
        write(os.path.join(self.bin, "sw_vers"), '#!/bin/sh\necho "99.1"\n')
        self.add_python()
        self.stub_easy_setup()
        self.stub_extras()

    # ---- stubs -------------------------------------------------------------------------------------------
    def add_python(self, mode="real"):
        path = os.path.join(self.bin, "python3")
        if os.path.exists(path):
            os.remove(path)
        if mode == "none":
            return
        real = os.path.realpath(sys.executable)
        if mode == "real":
            write(path, "#!/bin/sh\nexec '%s' \"$@\"\n" % real)
        elif mode == "old":  # runs, but the >=3.8 check (which mentions version_info) fails
            write(path, '#!/bin/sh\ncase "$*" in *version_info*) exit 1;; esac\nexec \'%s\' "$@"\n' % real)

    def add_uv(self, where=None, version="9.9.9", works=True):
        path = os.path.join(where or self.bin, "uv")
        write(path, '#!/bin/sh\n%s\necho "uv %s"\n' % ("" if works else "exit 1", version))
        return path

    def add_brew(self, rc=0, makes_uv=True):
        uvpath = os.path.join(self.bin, "uv")
        mk = ('printf "%%s\\n" "#!/bin/sh" "echo uv 9.9.9" > "%s"; chmod 755 "%s"' % (uvpath, uvpath)) if makes_uv else "true"
        write(os.path.join(self.bin, "brew"),
              '#!/bin/sh\necho "brew $*" >> "$VC_TEST_CALLS"\nif [ "%d" -eq 0 ]; then %s; fi\nexit %d\n' % (rc, mk, rc))

    def stub_easy_setup(self, body=None):
        write(os.path.join(self.repo, "easy", "setup.sh"), body or (
            '#!/bin/bash\n'
            'echo "setup pwd=$(pwd -P) argv=$*" >> "$VC_TEST_CALLS"\n'
            'echo "STUB-SETUP-RAN"\n'
            'if [ -n "${STUB_HANG:-}" ]; then\n'
            '  echo $$ > "$STUB_PIDFILE"\n'
            '  sh -c \'trap "" INT TERM HUP; echo $$ > "$STUB_WORKERFILE"; exec sleep 30\' &\n'
            '  sleep 30\n'
            'fi\n'
            'if [ -n "${STUB_CHILD_UV:-}" ]; then\n'
            '  export PATH="$VC_EXTRA_PATH:$PATH"\n'
            '  echo "child_uv=$(command -v uv)" >> "$VC_TEST_CALLS"\n'
            'fi\n'
            'exit "${STUB_SETUP_RC:-0}"\n'))

    def stub_extras(self):
        write(os.path.join(self.repo, "easy", "get_models_standalone.sh"),
              '#!/bin/bash\n'
              'echo "extras pwd=$(pwd -P) argv=$* NO_PAUSE=${VC_NO_PAUSE-unset}" >> "$VC_TEST_CALLS"\n'
              'exit "${STUB_EXTRA_RC:-0}"\n')

    # ---- running -----------------------------------------------------------------------------------------
    def env(self, extra=None):
        e = {"PATH": self.bin, "HOME": self.home, "TMPDIR": os.path.join(self.tmp, "tmpdir"), "LC_ALL": "C",
             "VC_EXTRA_PATH": "", "VC_HAL_DIR": self.hal, "VC_KILL_GRACE": "1",
             "VC_TEST_CALLS": self.calls, "VC_TEST_FORBIDDEN": self.forbidden,
             "FAKE_UNAME_S": "Darwin", "FAKE_UNAME_M": "arm64"}
        e.update(extra or {})
        return e

    def run(self, args=(), extra_env=None, cwd=None, stdin=subprocess.DEVNULL, timeout=60):
        proc = subprocess.run([BASH, os.path.join(self.repo, "setup.sh")] + list(args), env=self.env(extra_env),
                              cwd=cwd or self.tmp, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, timeout=timeout)
        self.check_clean()
        return proc.returncode, proc.stdout

    def check_clean(self):
        forbidden = read(self.forbidden)
        if forbidden:
            raise AssertionError("forbidden tool was called: %s" % forbidden)

    def run_pty(self, args, answers, extra_env=None, timeout=30):
        """Run with a real tty as stdin/stdout. answers: list of (wait_for_text, bytes_to_send)."""
        pid, fd = pty.fork()
        if pid == 0:
            os.chdir(self.tmp)
            os.execve(BASH, [BASH, os.path.join(self.repo, "setup.sh")] + list(args), self.env(extra_env))
        out = b""
        deadline = time.time() + timeout
        pending = list(answers)
        status = None
        while time.time() < deadline:
            r, _, _ = select.select([fd], [], [], 0.2)
            if r:
                try:
                    chunk = os.read(fd, 4096)
                except OSError:
                    chunk = b""
                if not chunk:
                    break
                out += chunk
                if pending and pending[0][0].encode() in out:
                    os.write(fd, pending.pop(0)[1])
        try:
            _, status = os.waitpid(pid, 0)
        except ChildProcessError:
            status = 0
        finally:
            os.close(fd)
        self.check_clean()
        return os.waitstatus_to_exitcode(status), out.decode("utf-8", "replace")

    def calls_list(self):
        return [line for line in read(self.calls).splitlines() if line.strip()]

    def calls_of(self, name):
        return [c for c in self.calls_list() if c.startswith(name + " ")]


class RootSetupBase(unittest.TestCase):
    def setUp(self):
        self.tmpobj = tempfile.TemporaryDirectory(prefix="vcroot-")
        self.addCleanup(self.tmpobj.cleanup)
        self.f = Fix(os.path.realpath(self.tmpobj.name))
        self.f.add_uv()

    def assertBanner(self, out):
        self.assertIn(BANNER_START, out)
        self.assertIn(BANNER_ALT, out)
        self.assertIn("BlackHole 2ch", out)
        self.assertIn("Ctrl-C", out)
        self.assertIn("easy/config.env", out)
        self.assertIn("rm -rf easy/.venv easy/.setup_done && bash setup.sh", out)

    def assertNoBanner(self, out):
        self.assertNotIn(BANNER_START, out)
        self.assertNotIn(BANNER_ALT, out)


# ============================================================================================ static checks
class T01_Static(unittest.TestCase):
    def setUp(self):
        self.assertTrue(os.path.exists(SETUP_SRC), "root setup.sh does not exist yet")
        self.src = read(SETUP_SRC)

    def test_syntax_and_mode(self):
        print("bash used by the tests:", subprocess.check_output([BASH, "--version"], text=True).splitlines()[0])
        self.assertEqual(subprocess.call([BASH, "-n", SETUP_SRC]), 0)
        self.assertTrue(os.access(SETUP_SRC, os.X_OK), "setup.sh must be executable")
        self.assertTrue(self.src.startswith("#!/bin/bash"))

    def test_no_set_e_no_sudo_no_bash4(self):
        code = [ln for ln in self.src.splitlines() if not ln.lstrip().startswith("#")]
        joined = "\n".join(code)
        self.assertIsNone(re.search(r"\bset\s+-[a-zA-Z]*e", joined), "set -e is not allowed")
        self.assertIsNone(re.search(r"\bsudo\b", joined), "sudo must never be executed")
        for pat in (r"\bmapfile\b", r"\breadarray\b", r"declare\s+-A", r",,\}", r"\^\^\}", r"\bcoproc\b"):
            self.assertIsNone(re.search(pat, joined), "bash>=4 construct: %s" % pat)

    def test_absolute_helpers_and_defaults(self):
        self.assertIn('"$BASH"', self.src)
        self.assertIn("/usr/bin/env", self.src)
        self.assertIn("/usr/bin/true", self.src)
        self.assertRegex(self.src, r"\$\{VC_HAL_DIR-/Library/Audio/Plug-Ins/HAL\}")
        self.assertRegex(self.src, r"\$\{VC_EXTRA_PATH-[^}]*\}")

    def test_T19d_no_env_flag_lock_bypass(self):
        self.assertNotIn("VC_SETUP_LOCKED", self.src)

    def test_T22_default_path_matches_real_easy_setup(self):
        real = read(REAL_EASY_SETUP)
        m = re.search(r'^export PATH="([^"]*?):\$PATH"', real, re.M)
        self.assertIsNotNone(m, "could not find the export PATH line in easy/setup.sh")
        m2 = re.search(r"\$\{VC_EXTRA_PATH-([^}]*)\}", self.src)
        self.assertIsNotNone(m2)
        self.assertEqual(m2.group(1), m.group(1), "root setup.sh default PATH prefix drifted from easy/setup.sh")


# ============================================================================================ preflight
class T02_Platform(RootSetupBase):
    def test_not_darwin(self):
        rc, out = self.f.run(extra_env={"FAKE_UNAME_S": "Linux"})
        self.assertEqual(rc, 1, out)
        self.assertIn("Linux", out)
        self.assertEqual(self.f.calls_list(), [])
        self.assertNoBanner(out)

    def test_not_arm64(self):
        rc, out = self.f.run(extra_env={"FAKE_UNAME_M": "x86_64"})
        self.assertEqual(rc, 1, out)
        self.assertIn("x86_64", out)
        self.assertEqual(self.f.calls_list(), [])

    def test_incomplete_checkout(self):
        os.remove(os.path.join(self.f.repo, "easy", "setup.sh"))
        rc, out = self.f.run()
        self.assertEqual(rc, 1, out)
        self.assertIn("easy/setup.sh", out)
        self.assertEqual(self.f.calls_list(), [])


class T05_Python(RootSetupBase):
    def test_python_absent_no_brew(self):
        self.f.add_python("none")
        rc, out = self.f.run()
        self.assertEqual(rc, 1, out)
        for text in ("xcode-select --install", "https://brew.sh", "brew install python"):
            self.assertIn(text, out)
        self.assertEqual(self.f.calls_of("setup"), [])

    def test_python_too_old(self):
        self.f.add_python("old")
        rc, out = self.f.run()
        self.assertEqual(rc, 1, out)
        self.assertIn("3.8", out)
        self.assertEqual(self.f.calls_of("setup"), [])

    def test_python_absent_with_brew_only_brew_hint(self):
        self.f.add_python("none")
        self.f.add_brew()
        rc, out = self.f.run()
        self.assertEqual(rc, 1, out)
        self.assertIn("brew install python", out)
        self.assertNotIn("https://brew.sh", out)
        self.assertEqual(self.f.calls_of("brew"), [], "brew must not be invoked for a hint")


class T06_Uv(RootSetupBase):
    def test_uv_present_brew_never_called(self):
        self.f.add_brew()
        rc, out = self.f.run()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.f.calls_of("brew"), [])
        self.assertRegex(out, r"uv: .*uv \(uv 9\.9\.9\)")
        self.assertEqual(len(self.f.calls_of("setup")), 1)

    def test_uv_missing_no_brew(self):
        os.remove(os.path.join(self.f.bin, "uv"))
        rc, out = self.f.run()
        self.assertEqual(rc, 1, out)
        self.assertIn("brew install uv", out)
        self.assertIn("https://brew.sh", out)
        self.assertEqual(self.f.calls_of("setup"), [])

    def test_uv_missing_brew_no_consent_without_tty(self):
        os.remove(os.path.join(self.f.bin, "uv"))
        self.f.add_brew()
        rc, out = self.f.run()
        self.assertEqual(rc, 1, out)
        self.assertEqual(self.f.calls_of("brew"), [])
        self.assertIn("brew install uv", out)
        self.assertEqual(self.f.calls_of("setup"), [])

    def test_uv_missing_brew_yes_flag(self):
        os.remove(os.path.join(self.f.bin, "uv"))
        self.f.add_brew()
        rc, out = self.f.run(["--yes"])
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.f.calls_of("brew"), ["brew install uv"])
        self.assertEqual(len(self.f.calls_of("setup")), 1)
        self.assertRegex(out, r"uv: .*uv \(uv 9\.9\.9\)")

    def test_brew_fails(self):
        os.remove(os.path.join(self.f.bin, "uv"))
        self.f.add_brew(rc=1, makes_uv=False)
        rc, out = self.f.run(["--yes"])
        self.assertEqual(rc, 1, out)
        self.assertEqual(self.f.calls_of("setup"), [])
        self.assertNoBanner(out)

    def test_brew_ok_but_uv_still_unusable(self):
        os.remove(os.path.join(self.f.bin, "uv"))
        self.f.add_brew(rc=0, makes_uv=False)
        rc, out = self.f.run(["--yes"])
        self.assertEqual(rc, 1, out)
        self.assertEqual(self.f.calls_of("brew"), ["brew install uv"])
        self.assertEqual(self.f.calls_of("setup"), [])


@unittest.skipUnless(hasattr(os, "waitstatus_to_exitcode"), "needs Python 3.9+")
class T10_Consent(RootSetupBase):
    def setUp(self):
        super().setUp()
        os.remove(os.path.join(self.f.bin, "uv"))
        self.f.add_brew()

    def test_answer_yes(self):
        rc, out = self.f.run_pty([], [("[y/N]", b"y\n")])
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.f.calls_of("brew"), ["brew install uv"])

    def test_answer_no(self):
        rc, out = self.f.run_pty([], [("[y/N]", b"n\n")])
        self.assertEqual(rc, 1, out)
        self.assertEqual(self.f.calls_of("brew"), [])
        self.assertEqual(self.f.calls_of("setup"), [])

    def test_eof(self):
        rc, out = self.f.run_pty([], [("[y/N]", b"\x04")])
        self.assertEqual(rc, 1, out)
        self.assertEqual(self.f.calls_of("brew"), [])


# ============================================================================================ main flow
class T13_Flow(RootSetupBase):
    def test_happy_path_from_other_cwd(self):
        other = os.path.join(self.f.tmp, "elsewhere")
        os.makedirs(other)
        rc, out = self.f.run(cwd=other)
        self.assertEqual(rc, 0, out)
        self.assertEqual(len(self.f.calls_of("setup")), 1)
        self.assertIn("argv= ", self.f.calls_of("setup")[0] + " ")
        self.assertIn("pwd=" + self.f.repo + " ", self.f.calls_of("setup")[0] + " ")
        self.assertEqual(self.f.calls_of("extras"), [])
        self.assertBanner(out)
        self.assertIn("macOS 99.1", out)
        self.assertLess(out.index("STUB-SETUP-RAN"), out.index(BANNER_START), "banner must come after setup")

    def test_banner_paths_are_shell_quoted(self):
        rc, out = self.f.run()
        self.assertEqual(rc, 0, out)
        lines = [ln.strip() for ln in out.splitlines()]
        cd_lines = [ln for ln in lines if ln.startswith("cd ")]
        self.assertTrue(cd_lines, out)
        shown = subprocess.run([BASH, "-c", cd_lines[0] + "; pwd -P"], capture_output=True, text=True)
        self.assertEqual(shown.stdout.strip(), os.path.realpath(self.f.repo), shown.stderr)
        py_lines = [ln for ln in lines if ln.endswith(" easy/vc_easy.py run") and not ln.startswith(("python3", "bash"))]
        self.assertTrue(py_lines, out)
        prefix = py_lines[0][: -len(" easy/vc_easy.py run")]
        ran = subprocess.run([BASH, "-c", prefix + ' -c "print(4321)"'], capture_output=True, text=True)
        self.assertEqual(ran.stdout.strip(), "4321", ran.stderr)

    def test_setup_fails(self):
        for extra in ([], ["--extra-voices"]):
            with self.subTest(args=extra):
                try:
                    os.remove(self.f.calls)
                except FileNotFoundError:
                    pass
                rc, out = self.f.run(extra, extra_env={"STUB_SETUP_RC": "5"})
                self.assertEqual(rc, 1, out)
                self.assertIn("exit 5", out)
                self.assertIn("easy/logs", out)
                self.assertNoBanner(out)
                self.assertEqual(self.f.calls_of("extras"), [])

    def test_idempotent_second_run(self):
        def tree():
            seen = set()
            for dp, dn, fn in os.walk(self.f.repo):
                for n in fn:
                    seen.add(os.path.relpath(os.path.join(dp, n), self.f.repo))
            return seen
        rc1, out1 = self.f.run()
        t1 = tree()
        rc2, out2 = self.f.run()
        self.assertEqual((rc1, rc2), (0, 0), out1 + out2)
        self.assertEqual(tree(), t1)
        self.assertEqual(len(self.f.calls_of("setup")), 2)
        self.assertTrue(os.path.exists(self.f.lock), "the lock file must be left in place")


class T15_Extras(RootSetupBase):
    def test_extras_ok(self):
        rc, out = self.f.run(["--extra-voices"])
        self.assertEqual(rc, 0, out)
        calls = self.f.calls_list()
        kinds = [c.split()[0] for c in calls]
        self.assertEqual(kinds, ["setup", "extras"], calls)
        ex = self.f.calls_of("extras")[0]
        self.assertIn("argv=--no-install --extra-voices NO_PAUSE=1", ex)
        self.assertIn("pwd=" + self.f.repo + " ", ex + " ")
        self.assertBanner(out)
        self.assertIn("not load", out)
        self.assertIn("macOS 99.1", out)

    def test_extras_failure_exit_3(self):
        rc, out = self.f.run(["--extra-voices"], extra_env={"STUB_EXTRA_RC": "1"})
        self.assertEqual(rc, 3, out)
        self.assertBanner(out)
        self.assertIn("bash easy/get_models_standalone.sh --no-install --extra-voices", out)

    def test_extras_not_requested_not_run(self):
        rc, out = self.f.run()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.f.calls_of("extras"), [])


class T17_BlackHole(RootSetupBase):
    def test_missing_is_a_warning_only(self):
        rc, out = self.f.run()
        self.assertEqual(rc, 0, out)
        self.assertIn("brew install --cask blackhole-2ch", out)

    def test_present_no_warning(self):
        os.makedirs(os.path.join(self.f.hal, "BlackHole2ch.driver"))
        rc, out = self.f.run()
        self.assertEqual(rc, 0, out)
        self.assertNotIn("brew install --cask blackhole-2ch", out)


class T18_Args(RootSetupBase):
    def test_help_variants_exit_0(self):
        for args in (["--help"], ["-h"], ["--yes", "--help"], ["--help", "--bogus"], ["--extra-voices", "-h"]):
            with self.subTest(args=args):
                rc, out = self.f.run(args)
                self.assertEqual(rc, 0, out)
                self.assertIn("--extra-voices", out)
                self.assertIn("--yes", out)
                self.assertEqual(self.f.calls_list(), [])

    def test_unknown_option_exit_2(self):
        for args in (["--bogus"], ["--bogus", "--help"], ["--extra-voices", "--nope"]):
            with self.subTest(args=args):
                rc, out = self.f.run(args)
                self.assertEqual(rc, 2, out)
                self.assertIn("unknown option", out)
                self.assertEqual(self.f.calls_list(), [])


# ============================================================================================ lock (C5)
class T19_Lock(RootSetupBase):
    def hold_lock(self):
        fd = os.open(self.f.lock, os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.addCleanup(os.close, fd)
        return fd

    def test_busy_lock_exit_4_even_with_env_flag(self):
        self.hold_lock()
        rc, out = self.f.run(["--extra-voices"], extra_env={"VC_SETUP_LOCKED": "1"})
        self.assertEqual(rc, 4, out)
        self.assertIn("close it first", out)
        self.assertEqual(self.f.calls_list(), [])
        self.assertNoBanner(out)

    def test_busy_before_any_prompt_or_brew(self):
        os.remove(os.path.join(self.f.bin, "uv"))
        self.f.add_brew()
        self.hold_lock()
        rc, out = self.f.run(["--yes"])
        self.assertEqual(rc, 4, out)
        self.assertEqual(self.f.calls_of("brew"), [])

    def test_released_lock_runs_and_lock_file_stays(self):
        fd = self.hold_lock()
        rc, _ = self.f.run()
        self.assertEqual(rc, 4)
        fcntl.flock(fd, fcntl.LOCK_UN)
        rc, out = self.f.run()
        self.assertEqual(rc, 0, out)
        self.assertTrue(os.path.exists(self.f.lock))
        self.assertTrue(lock_free(self.f.lock), "the lock must be free after a normal run")

    def test_T19e_cancel_keeps_lock_until_whole_group_is_gone(self):
        pidfile = os.path.join(self.f.tmp, "stub.pid")
        workerfile = os.path.join(self.f.tmp, "worker.pid")
        env = self.f.env({"STUB_HANG": "1", "STUB_PIDFILE": pidfile, "STUB_WORKERFILE": workerfile})
        proc = subprocess.Popen([BASH, os.path.join(self.f.repo, "setup.sh")], env=env, cwd=self.f.tmp,
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, start_new_session=True)
        self.addCleanup(lambda: proc.poll() is None and os.killpg(proc.pid, signal.SIGKILL))
        deadline = time.time() + 20
        while time.time() < deadline and not (read(pidfile).strip() and read(workerfile).strip()):
            time.sleep(0.05)
        self.assertTrue(read(workerfile).strip(), "stub never started its worker")
        worker = int(read(workerfile).strip())
        stub = int(read(pidfile).strip())
        self.assertTrue(pid_alive(worker) and pid_alive(stub))
        self.assertFalse(lock_free(self.f.lock), "lock must be held while the installer runs")
        os.killpg(proc.pid, signal.SIGINT)
        violation = None
        t_end = time.time() + 15
        worker_gone_at = None
        while time.time() < t_end:
            alive = pid_alive(worker)
            free = lock_free(self.f.lock)
            if alive and free:
                violation = "lock was free while the worker (pid %d) was still alive" % worker
                break
            if not alive and worker_gone_at is None:
                worker_gone_at = time.time()
            if proc.poll() is not None and not alive:
                break
            time.sleep(0.05)
        out = proc.communicate(timeout=20)[0] if proc.poll() is None else proc.stdout.read()
        self.assertIsNone(violation, violation)
        self.assertFalse(pid_alive(worker), "worker survived the cancel")
        self.assertFalse(pid_alive(stub), "stub survived the cancel")
        self.assertGreaterEqual(proc.returncode, 128, out)
        self.assertNoBanner(out)
        self.assertEqual(self.f.calls_of("extras"), [])
        self.assertTrue(lock_free(self.f.lock), "lock must be free after the group is gone")


# ============================================================================================ uv equivalence (C12)
class T21_UvEquivalence(RootSetupBase):
    def dirs(self):
        d1, d2 = os.path.join(self.f.tmp, "pre1"), os.path.join(self.f.tmp, "pre2")
        os.makedirs(d1)
        os.makedirs(d2)
        return d1, d2

    def test_wrapper_and_child_pick_the_same_uv(self):
        d1, d2 = self.dirs()
        u1 = self.f.add_uv(d1, "1.1.1")
        self.f.add_uv(d2, "2.2.2")
        self.f.add_uv(self.f.bin, "3.3.3")
        extra = "%s:%s" % (d1, d2)
        rc, out = self.f.run(extra_env={"VC_EXTRA_PATH": extra, "STUB_CHILD_UV": "1"})
        self.assertEqual(rc, 0, out)
        m = re.search(r"uv: (.*?) \(uv 1\.1\.1\)", out)
        self.assertIsNotNone(m, out)
        self.assertEqual(m.group(1), u1)
        child = [c for c in self.f.calls_list() if c.startswith("child_uv=")]
        self.assertEqual(child, ["child_uv=" + u1])

    def test_stale_first_uv_is_reported_and_blocks(self):
        d1, d2 = self.dirs()
        stale = self.f.add_uv(d1, "0.0.1", works=False)
        self.f.add_uv(d2, "2.2.2")
        rc, out = self.f.run(extra_env={"VC_EXTRA_PATH": "%s:%s" % (d1, d2)})
        self.assertEqual(rc, 1, out)
        self.assertIn(stale, out)
        self.assertEqual(self.f.calls_of("setup"), [])

    def test_empty_components_are_dropped(self):
        d1, _ = self.dirs()
        self.f.add_uv(d1, "1.1.1")
        rc, out = self.f.run(extra_env={"VC_EXTRA_PATH": ":%s::" % d1})
        self.assertEqual(rc, 0, out)
        self.assertIn("(uv 1.1.1)", out)


# ============================================================================================ rev 5 (T27-T36)
# Helpers below are new; the fixture (Fix), the stubs and the existing tests above are unchanged.
PROMPT_TEXT = "Install uv with Homebrew"
CANCEL_CASES = (("SIGINT", signal.SIGINT, 130), ("SIGTERM", signal.SIGTERM, 143))
# easy/setup.sh stub that exits 0 at once but leaves a worker (same process group) that lives ~3 s.
LINGER_BODY = (
    "#!/bin/bash\n"
    'echo "setup pwd=$(pwd -P) argv=$*" >> "$VC_TEST_CALLS"\n'
    'echo "STUB-SETUP-RAN"\n'
    "sh -c 'echo $$ > \"$STUB_WORKERFILE\"; exec sleep 3' &\n"
    "exit 0\n"
)
# easy/get_models_standalone.sh stub: records its pid/worker pid, the worker ignores TERM and INT.
HANG_EXTRAS_BODY = (
    "#!/bin/bash\n"
    'echo "extras pwd=$(pwd -P) argv=$* NO_PAUSE=${VC_NO_PAUSE-unset}" >> "$VC_TEST_CALLS"\n'
    'echo $$ > "$STUB_PIDFILE"\n'
    "sh -c 'trap \"\" INT TERM HUP; echo $$ > \"$STUB_WORKERFILE\"; exec sleep 30' &\n"
    "sleep 30\n"
    "exit 0\n"
)
PRINT_PATH_BODY = '#!/bin/bash\necho "PATH=$PATH" >> "$VC_TEST_CALLS"\nexit 0\n'


def read_int(path):
    try:
        return int(read(path).strip())
    except ValueError:
        return 0


def wait_for_pid(path, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        pid = read_int(path)
        if pid > 0:
            return pid
        time.sleep(0.05)
    raise AssertionError("no pid was written to %s within %d s" % (path, timeout))


def kill_hard(*pids):
    """Best-effort SIGKILL of process groups and processes (cleanup only)."""
    for pid in pids:
        if pid <= 0:
            continue
        for call in (os.killpg, os.kill):
            try:
                call(pid, signal.SIGKILL)
            except OSError:
                pass


def hold_lock_elsewhere(testcase, lock_path):
    """Take the flock on lock_path in a separate helper process; it releases when its stdin closes."""
    code = ("import fcntl, os, sys\n"
            "fd = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR, 0o600)\n"
            "fcntl.flock(fd, fcntl.LOCK_EX)\n"
            "sys.stdout.write('locked\\n')\n"
            "sys.stdout.flush()\n"
            "sys.stdin.read()\n")
    proc = subprocess.Popen([sys.executable, "-c", code, lock_path], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)

    def stop():
        try:
            proc.stdin.close()
            proc.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            proc.kill()
            proc.wait()
        finally:
            proc.stdout.close()

    testcase.addCleanup(stop)
    ready, _, _ = select.select([proc.stdout], [], [], 10)
    testcase.assertTrue(ready, "lock holder helper did not start")
    testcase.assertEqual(proc.stdout.readline().strip(), "locked")
    return proc


def pty_session(fix, args, answers, extra_env=None, timeout=15):
    """Run setup.sh on a real pty. answers: list of (text_to_wait_for, bytes_to_send).

    Bounded: if the child outlives timeout it is SIGKILLed and AssertionError is raised.
    Returns (exit_code_or_negative_signal, output_text).
    """
    pid, fd = pty.fork()
    if pid == 0:
        try:
            os.chdir(fix.tmp)
            os.execve(BASH, [BASH, os.path.join(fix.repo, "setup.sh")] + list(args), fix.env(extra_env))
        finally:
            os._exit(127)
    out = b""
    pending = list(answers)
    deadline = time.time() + timeout
    timed_out = False
    while True:
        if time.time() >= deadline:
            timed_out = True
            break
        ready, _, _ = select.select([fd], [], [], 0.2)
        if not ready:
            continue
        try:
            chunk = os.read(fd, 4096)
        except OSError:
            chunk = b""
        if not chunk:
            break
        out += chunk
        if pending and pending[0][0].encode() in out:
            os.write(fd, pending.pop(0)[1])
    status = None
    end = time.time() + 5
    while status is None and time.time() < end:
        done, st = os.waitpid(pid, os.WNOHANG)
        if done:
            status = st
        else:
            time.sleep(0.05)
    if status is None:
        os.kill(pid, signal.SIGKILL)
        _, status = os.waitpid(pid, 0)
    os.close(fd)
    fix.check_clean()
    text = out.decode("utf-8", "replace")
    if timed_out:
        raise AssertionError("pty run exceeded %s s and was killed; output tail:\n%s" % (timeout, text[-800:]))
    return os.waitstatus_to_exitcode(status), text


class StageRun:
    """One wrapper process started by StageCancelBase.start_wrapper, with its own pid and output files."""


def reap_run(run):
    kill_hard(run.proc.pid, read_int(run.pidfile), read_int(run.workerfile))
    try:
        run.proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    run.outfh.close()


class StageCancelBase(RootSetupBase):
    def start_wrapper(self, tag, args=(), extra_env=None, preexec=None):
        """Start setup.sh in its own session. The stub stages record their pid in STUB_PIDFILE and their
        lingering worker's pid in STUB_WORKERFILE (both per-run files)."""
        run = StageRun()
        run.pidfile = os.path.join(self.f.tmp, "%s.stage.pid" % tag)
        run.workerfile = os.path.join(self.f.tmp, "%s.worker.pid" % tag)
        run.out_path = os.path.join(self.f.tmp, "%s.out" % tag)
        for path in (run.pidfile, run.workerfile):
            if os.path.exists(path):
                os.remove(path)
        merged = dict(extra_env or {})
        merged.update({"STUB_PIDFILE": run.pidfile, "STUB_WORKERFILE": run.workerfile})
        run.outfh = open(run.out_path, "w")
        self.addCleanup(reap_run, run)
        run.proc = subprocess.Popen([BASH, os.path.join(self.f.repo, "setup.sh")] + list(args),
                                    env=self.f.env(merged), cwd=self.f.tmp, stdin=subprocess.DEVNULL,
                                    stdout=run.outfh, stderr=subprocess.STDOUT, start_new_session=True,
                                    preexec_fn=preexec)
        return run

    def cancel_and_check(self, run, sig, target, want_rc, stub, worker, deadline=15):
        """Send sig to the wrapper's process group (target='group') or only to its pid ('pid').

        Polls until the wrapper exits. Violation = the lock is free (or the wrapper is gone) while the
        worker is still alive. Then checks: worker and stage dead, exact exit code, no banner, lock free.
        """
        if target == "group":
            os.killpg(run.proc.pid, sig)
        else:
            os.kill(run.proc.pid, sig)
        violation = None
        end = time.time() + deadline
        while time.time() < end:
            exited = run.proc.poll() is not None
            free = lock_free(self.f.lock)
            alive = pid_alive(worker)
            if alive and (free or exited):
                violation = ("lock free or wrapper gone while worker pid %d is alive (exited=%s, lock_free=%s)"
                             % (worker, exited, free))
                break
            if exited and not alive:
                break
            time.sleep(0.05)
        out = read(run.out_path)
        self.assertIsNone(violation, (violation or "") + "\n" + out[-600:])
        self.assertIsNotNone(run.proc.poll(), "wrapper still running %d s after the signal\n%s"
                             % (deadline, out[-600:]))
        self.assertFalse(pid_alive(worker), "worker survived the cancel")
        self.assertFalse(pid_alive(stub), "stage process survived the cancel")
        self.assertEqual(run.proc.returncode, want_rc, out)
        self.assertNoBanner(out)
        self.assertTrue(lock_free(self.f.lock), "lock must be free after the group is gone")
        self.f.check_clean()


@unittest.skipUnless(hasattr(os, "waitstatus_to_exitcode"), "needs Python 3.9+")
class T27_BusyPty(RootSetupBase):
    def setUp(self):
        super().setUp()
        os.remove(os.path.join(self.f.bin, "uv"))
        self.f.add_brew()

    def test_T27_busy_lock_exits_4_before_any_prompt_in_pty(self):
        self.assertIn(PROMPT_TEXT, read(SETUP_SRC), "prompt text drifted: update PROMPT_TEXT")
        hold_lock_elsewhere(self, self.f.lock)
        self.assertFalse(lock_free(self.f.lock), "helper must hold the lock")
        rc, out = pty_session(self.f, [], [], timeout=15)
        self.assertEqual(rc, 4, out)
        self.assertIn("close it first", out)
        self.assertNotIn(PROMPT_TEXT, out)
        self.assertEqual(self.f.calls_of("brew"), [], out)
        self.assertEqual(self.f.calls_of("setup"), [])
        self.assertNoBanner(out)


@unittest.skipUnless(hasattr(os, "waitstatus_to_exitcode"), "needs Python 3.9+")
class T28_ConsentCtrlC(RootSetupBase):
    def setUp(self):
        super().setUp()
        os.remove(os.path.join(self.f.bin, "uv"))
        self.f.add_brew()

    def test_T28_ctrl_c_at_consent_prompt_exits_130_without_brew(self):
        self.assertIn(PROMPT_TEXT, read(SETUP_SRC), "prompt text drifted: update PROMPT_TEXT")
        rc, out = pty_session(self.f, [], [(PROMPT_TEXT, b"\x03")], timeout=15)
        self.assertIn(PROMPT_TEXT, out)
        self.assertEqual(rc, 130, out)
        self.assertEqual(self.f.calls_of("brew"), [], out)
        self.assertEqual(self.f.calls_of("setup"), [])
        self.assertNoBanner(out)


class T29_StageCancel(StageCancelBase):
    def test_T29_stage1_cancel_exact_codes(self):
        for name, sig, want in CANCEL_CASES:
            with self.subTest(signal=name):
                run = self.start_wrapper("t29-" + name, extra_env={"STUB_HANG": "1", "VC_KILL_GRACE": "1"})
                stub = wait_for_pid(run.pidfile)
                worker = wait_for_pid(run.workerfile)
                self.assertTrue(pid_alive(worker) and pid_alive(stub))
                self.assertFalse(lock_free(self.f.lock), "lock must be held while stage 1 runs")
                self.cancel_and_check(run, sig, "group", want, stub, worker)
                self.assertEqual(self.f.calls_of("extras"), [])


class T30_StageCancelStage2(StageCancelBase):
    def test_T30_stage2_cancel_keeps_lock_until_group_gone(self):
        write(os.path.join(self.f.repo, "easy", "get_models_standalone.sh"), HANG_EXTRAS_BODY)
        for name, sig, want in CANCEL_CASES:
            with self.subTest(signal=name):
                run = self.start_wrapper("t30-" + name, ["--extra-voices", "--yes"],
                                         extra_env={"VC_KILL_GRACE": "1"})
                stub = wait_for_pid(run.pidfile)
                worker = wait_for_pid(run.workerfile)
                self.assertTrue(pid_alive(worker) and pid_alive(stub))
                self.assertFalse(lock_free(self.f.lock), "lock must be held while stage 2 runs")
                self.cancel_and_check(run, sig, "group", want, stub, worker)
                self.assertTrue(self.f.calls_of("extras"), "stage 2 never started")


class T31_LingeringWorker(StageCancelBase):
    def test_T31_normal_exit_with_lingering_worker_holds_lock(self):
        self.f.stub_easy_setup(LINGER_BODY)
        run = self.start_wrapper("t31")
        worker = wait_for_pid(run.workerfile)
        self.assertTrue(pid_alive(worker))
        violation = None
        seen_running_with_worker = 0
        end = time.time() + 20
        while time.time() < end:
            exited = run.proc.poll() is not None
            free = lock_free(self.f.lock)
            alive = pid_alive(worker)
            if alive and (free or exited):
                violation = ("wrapper exited or lock free while worker pid %d lives (exited=%s, lock_free=%s)"
                             % (worker, exited, free))
                break
            if alive and not exited:
                seen_running_with_worker += 1
            if exited and not alive:
                break
            time.sleep(0.05)
        out = read(run.out_path)
        self.assertIsNone(violation, (violation or "") + "\n" + out[-600:])
        self.assertGreater(seen_running_with_worker, 0, "wrapper was never observed running with the worker alive")
        rc = run.proc.wait(timeout=5)
        self.assertEqual(rc, 0, out)
        self.assertBanner(out)
        self.assertFalse(pid_alive(worker))
        self.assertTrue(lock_free(self.f.lock), "lock must be free after the worker is gone")


class T32_WrapperPidOnly(StageCancelBase):
    def test_T32_signal_to_wrapper_pid_only_is_forwarded(self):
        run = self.start_wrapper("t32", extra_env={"STUB_HANG": "1", "VC_KILL_GRACE": "2"})
        stub = wait_for_pid(run.pidfile)
        worker = wait_for_pid(run.workerfile)
        self.assertTrue(pid_alive(worker) and pid_alive(stub))
        self.assertFalse(lock_free(self.f.lock), "lock must be held while stage 1 runs")
        self.cancel_and_check(run, signal.SIGTERM, "pid", 143, stub, worker, deadline=25)


class T33_DollarPath(RootSetupBase):
    def test_T33_banner_with_dollar_in_repo_path(self):
        odd = os.path.join(os.path.realpath(self.tmpobj.name), "a$HOME b'c")
        os.makedirs(odd)
        f = Fix(odd)
        f.add_uv()
        rc, out = f.run()
        self.assertEqual(rc, 0, out)
        lines = [ln.strip() for ln in out.splitlines()]
        cd_lines = [ln for ln in lines if ln.startswith("cd ")]
        self.assertTrue(cd_lines, out)
        self.assertIn("$HOME", cd_lines[0], "sanity: the printed path must contain the literal $HOME")
        shown = subprocess.run([BASH, "-c", cd_lines[0] + "; pwd -P"], capture_output=True, text=True)
        self.assertEqual(shown.stdout.strip(), os.path.realpath(f.repo), shown.stderr)


class T34_EmptyExtraPath(RootSetupBase):
    def test_T34_empty_vc_extra_path_adds_no_empty_component(self):
        self.f.stub_easy_setup(PRINT_PATH_BODY)
        rc, out = self.f.run(extra_env={"VC_EXTRA_PATH": ""})
        self.assertEqual(rc, 0, out)
        lines = [c for c in self.f.calls_list() if c.startswith("PATH=")]
        self.assertEqual(len(lines), 1, self.f.calls_list())
        path = lines[0][len("PATH="):]
        self.assertTrue(path, "PATH seen by the stage is empty")
        self.assertFalse(path.startswith(":"), path)
        self.assertNotIn("::", path)
        self.assertFalse(path.endswith(":"), path)
        self.assertNotIn("", path.split(":"), path)
        self.assertIn(self.f.bin, path.split(":"))


class T35_CdpathRelative(RootSetupBase):
    def test_T35_cdpath_and_relative_invocation(self):
        decoy_parent = os.path.join(self.f.tmp, "decoy")
        os.makedirs(os.path.join(decoy_parent, WEIRD_REPO))
        proc = subprocess.run([BASH, WEIRD_REPO + "/setup.sh"], env=self.f.env({"CDPATH": decoy_parent}),
                              cwd=self.f.tmp, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, timeout=60)
        self.f.check_clean()
        out = proc.stdout
        self.assertEqual(proc.returncode, 0, out)
        setup_calls = self.f.calls_of("setup")
        self.assertEqual(len(setup_calls), 1, out)
        self.assertIn("pwd=" + os.path.realpath(self.f.repo) + " ", setup_calls[0] + " ")
        self.assertBanner(out)


class T36_NoHome(RootSetupBase):
    def test_T36_missing_home_does_not_crash(self):
        env = self.f.env()
        del env["HOME"]
        del env["VC_EXTRA_PATH"]  # both removed: the default PATH expression (which uses HOME) must run
        proc = subprocess.run([BASH, os.path.join(self.f.repo, "setup.sh")], env=env, cwd=self.f.tmp,
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, timeout=60)
        self.f.check_clean()
        out = proc.stdout
        self.assertNotIn("unbound variable", out)
        self.assertEqual(proc.returncode, 0, out)
        self.assertBanner(out)


# ============================================================================================ rev 6 (T37)
# python3 shim: the stage-1 lock helper (its argv has the helper code and easy/setup.sh) announces itself with the
# marker $VC_TEST_PAUSED and waits for $VC_TEST_GO before exec'ing the real python. Every other call execs at once.
SIGINT_SHIM = (
    "#!/bin/sh\n"
    "case \"$*\" in\n"
    "  *fcntl*easy/setup.sh*)\n"
    "    : > \"$VC_TEST_PAUSED\"\n"
    "    i=0\n"
    "    while [ ! -e \"$VC_TEST_GO\" ] && [ \"$i\" -lt 1000 ]; do\n"
    "        sleep 0.02\n"
    "        i=$((i + 1))\n"
    "    done\n"
    "    ;;\n"
    "esac\n"
    "exec '@REAL@' \"$@\"\n"
)
# easy/setup.sh stub for T37: records that the stage started, then runs for 2 s.
STAGE_RAN_BODY = (
    "#!/bin/bash\n"
    ': > "$VC_TEST_STAGE_RAN"\n'
    "sleep 2\n"
    "exit 0\n"
)


class T37_SigintBeforeHelperReady(StageCancelBase):
    def test_T37_sigint_before_helper_ready_still_cancels_the_stage(self):
        def group_alive(pgid):
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:
                return False
            except PermissionError:
                return True
            return True

        real = os.path.realpath(sys.executable)
        write(os.path.join(self.f.bin, "python3"), SIGINT_SHIM.replace("@REAL@", real))
        self.f.stub_easy_setup(STAGE_RAN_BODY)
        paused = os.path.join(self.f.tmp, "paused")
        go = os.path.join(self.f.tmp, "go")
        stage_ran = os.path.join(self.f.tmp, "stage_ran")
        run = self.start_wrapper("t37", extra_env={"VC_TEST_PAUSED": paused, "VC_TEST_GO": go,
                                                  "VC_TEST_STAGE_RAN": stage_ran})
        end = time.time() + 20
        while not os.path.exists(paused):
            self.assertIsNone(run.proc.poll(), "wrapper exited before the stage lock helper paused\n"
                              + read(run.out_path)[-600:])
            self.assertLess(time.time(), end, "stage lock helper never paused\n" + read(run.out_path)[-600:])
            time.sleep(0.02)
        os.kill(run.proc.pid, signal.SIGINT)  # the wrapper PID only
        time.sleep(0.3)
        open(go, "w").close()
        try:
            rc = run.proc.wait(timeout=25)
        except subprocess.TimeoutExpired:
            self.fail("wrapper still running 25 s after the lock helper was released\n"
                      + read(run.out_path)[-600:])
        out = read(run.out_path)
        self.assertEqual(rc, 130, out)
        self.assertFalse(os.path.exists(stage_ran),
                         "the stage ran although Ctrl-C arrived before the lock helper was ready\n" + out[-600:])
        self.assertNoBanner(out)
        self.assertTrue(lock_free(self.f.lock), "lock must be free after exit")
        self.assertFalse(group_alive(run.proc.pid), "stray processes left in the wrapper's process group")
        self.f.check_clean()


# ============================================================================================ rev 6 (T38-T40)
# Stage stub for T38-T40: records its own pid (its process group, the stage runs in its own session) and the marker.
STAGE_TRACK_BODY = (
    "#!/bin/bash\n"
    'echo $$ > "$VC_TEST_STAGE_PID"\n'
    ': > "$VC_TEST_STAGE_RAN"\n'
    "sleep 2\n"
    "exit 0\n"
)


def ignore_usr1():
    """preexec_fn: the wrapper inherits SIGUSR1 as SIG_IGN (Bash cannot trap an inherited ignored signal)."""
    signal.signal(signal.SIGUSR1, signal.SIG_IGN)


def group_alive(pgid):
    """True if any process is still in process group pgid (zombies count). pgid <= 0 is never alive."""
    if pgid <= 0:
        return False
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class PausedStartBase(StageCancelBase):
    def start_paused(self, tag, preexec=None):
        """Start the wrapper with the stage-1 lock helper paused before it starts (same shim as T37).

        Returns (run, marks) where marks maps 'go', 'stage_ran' and 'stage_pid' to per-test file paths.
        """
        real = os.path.realpath(sys.executable)
        write(os.path.join(self.f.bin, "python3"), SIGINT_SHIM.replace("@REAL@", real))
        self.f.stub_easy_setup(STAGE_TRACK_BODY)
        marks = {name: os.path.join(self.f.tmp, name) for name in ("paused", "go", "stage_ran", "stage_pid")}
        run = self.start_wrapper(tag, extra_env={"VC_TEST_PAUSED": marks["paused"], "VC_TEST_GO": marks["go"],
                                                 "VC_TEST_STAGE_RAN": marks["stage_ran"],
                                                 "VC_TEST_STAGE_PID": marks["stage_pid"]},
                                 preexec=preexec)
        self.addCleanup(lambda: kill_hard(read_int(marks["stage_pid"])))
        end = time.time() + 20
        while not os.path.exists(marks["paused"]):
            self.assertIsNone(run.proc.poll(), "wrapper exited before the stage lock helper paused\n"
                              + read(run.out_path)[-600:])
            self.assertLess(time.time(), end, "stage lock helper never paused\n" + read(run.out_path)[-600:])
            time.sleep(0.02)
        return run, marks

    def release_and_check(self, run, marks, want_rc):
        time.sleep(0.3)
        open(marks["go"], "w").close()
        try:
            rc = run.proc.wait(timeout=25)
        except subprocess.TimeoutExpired:
            self.fail("wrapper still running 25 s after the lock helper was released\n"
                      + read(run.out_path)[-600:])
        out = read(run.out_path)
        self.assertEqual(rc, want_rc, out)
        self.assertFalse(os.path.exists(marks["stage_ran"]),
                         "the stage ran although the cancel arrived before the lock helper was ready\n" + out[-600:])
        self.assertNoBanner(out)
        self.assertTrue(lock_free(self.f.lock), "lock must be free after exit")
        self.assertFalse(group_alive(run.proc.pid), "stray processes left in the wrapper's process group")
        self.assertFalse(group_alive(read_int(marks["stage_pid"])), "stage process group survived")
        self.f.check_clean()


class T38_SigintInheritedIgnoredUsr1(PausedStartBase):
    def test_T38_sigint_before_helper_ready_with_sigusr1_ignored(self):
        run, marks = self.start_paused("t38", preexec=ignore_usr1)
        os.kill(run.proc.pid, signal.SIGINT)  # the wrapper PID only
        self.release_and_check(run, marks, want_rc=130)


class T39_SigtermBeforeHelperReady(PausedStartBase):
    def test_T39_sigterm_before_helper_ready_exact_143(self):
        run, marks = self.start_paused("t39")
        os.kill(run.proc.pid, signal.SIGTERM)  # the wrapper PID only
        self.release_and_check(run, marks, want_rc=143)


class T40_WrapperKilledBeforeGo(PausedStartBase):
    def test_T40_wrapper_killed_before_go_helper_does_not_start_stage(self):
        run, marks = self.start_paused("t40")
        os.kill(run.proc.pid, signal.SIGKILL)  # the wrapper cannot clean up
        end = time.time() + 5
        while run.proc.poll() is None and time.time() < end:
            time.sleep(0.02)
        self.assertIsNotNone(run.proc.poll(), "wrapper survived SIGKILL")
        self.assertTrue(group_alive(run.proc.pid), "lock helper should still be paused in the wrapper's group")
        open(marks["go"], "w").close()
        violation = None
        end = time.time() + 15
        while time.time() < end:
            if os.path.exists(marks["stage_ran"]):
                violation = "the stage started although the wrapper was killed before GO"
                break
            if not group_alive(run.proc.pid) and not group_alive(read_int(marks["stage_pid"])):
                break
            time.sleep(0.05)
        out = read(run.out_path)
        self.assertIsNone(violation, (violation or "") + "\n" + out[-600:])
        self.assertFalse(group_alive(run.proc.pid), "lock helper still alive 15 s after GO")
        self.assertFalse(group_alive(read_int(marks["stage_pid"])), "stage process group survived")
        self.assertFalse(os.path.exists(marks["stage_ran"]), "stage marker appeared")
        self.assertTrue(lock_free(self.f.lock), "lock must be free after the helper is gone")
        self.assertNoBanner(out)
        self.f.check_clean()


# ============================================================================================ rev 6 (T41-T42)
# sleep shim for T41. The wrapper's READY poll runs once for the early busy probe (locked_run /usr/bin/true) and once
# for the core stage (locked_run easy/setup.sh). Every poll passes through to /bin/sleep, except the first one that runs
# while a lock helper of this wrapper, whose argv has easy/setup.sh (the core stage), exists. The probe helper has
# already exited by then, because the wrapper waits for it. That poll blocks until $VC_TEST_RELEASE_SLEEP exists.
SLEEP_SHIM = (
    "#!/bin/sh\n"
    "if [ ! -e \"$VC_TEST_SLEEP_STARTED\" ] && /bin/ps -axww -o ppid=,args= | /usr/bin/grep -q \"^ *$PPID .*easy/setup.sh\"; then\n"
    "    echo $$ > \"$VC_TEST_SLEEP_STARTED\"\n"
    "    i=0\n"
    "    while [ ! -e \"$VC_TEST_RELEASE_SLEEP\" ] && [ \"$i\" -lt 400 ]; do\n"
    "        /bin/sleep 0.05\n"
    "        i=$((i + 1))\n"
    "    done\n"
    "fi\n"
    "exec /bin/sleep \"$@\"\n"
)
# easy/setup.sh stub for T42: holds the step open until $VC_TEST_RELEASE exists (bounded to about 20 s).
STAGE_HOLD_BODY = (
    "#!/bin/bash\n"
    ': > "$VC_TEST_STAGE_RAN"\n'
    "i=0\n"
    'while [ ! -e "$VC_TEST_RELEASE" ] && [ "$i" -lt 400 ]; do\n'
    "  sleep 0.05\n"
    "  i=$((i + 1))\n"
    "done\n"
    "exit 0\n"
)


def process_table():
    """(pid, ppid) for every process, read from ps."""
    out = subprocess.run(["/bin/ps", "-axo", "pid=,ppid="], capture_output=True, text=True).stdout
    table = []
    for line in out.splitlines():
        fields = line.split()
        if len(fields) == 2 and all(f.isdigit() for f in fields):
            table.append((int(fields[0]), int(fields[1])))
    return table


def children_of(parent):
    if parent <= 0:
        return []
    return [pid for pid, ppid in process_table() if ppid == parent and pid != parent]


def kill_pid(pid, sig=signal.SIGKILL):
    """Best-effort signal to one process (cleanup only). Never signals a process group."""
    if pid > 0:
        try:
            os.kill(pid, sig)
        except OSError:
            pass


def find_lock_helper(wrapper_pid, lock_path):
    """(helper_pid, ready_path, go_path, argv_text) of the lock helper that the wrapper started, read from its argv.

    locked_run starts the helper as: python3 -c CODE LOCK READY GO WRAPPER_PID CMD... so the two marker paths
    follow the lock path, and CMD (the stage command) is in argv_text. Returns None if no such child exists.
    """
    pattern = re.compile(re.escape(lock_path) + (r" (\S+) (\S+) %d(?!\d)" % wrapper_pid))
    for pid in children_of(wrapper_pid):
        args = subprocess.run(["/bin/ps", "-ww", "-o", "args=", "-p", str(pid)],
                              capture_output=True, text=True).stdout
        match = pattern.search(args)
        if match:
            return pid, match.group(1), match.group(2), args
    return None


def kill_tree_under(pid):
    """Freeze pid so it cannot fork, SIGKILL its children, then SIGKILL pid. Cleanup only."""
    if pid <= 0:
        return
    kill_pid(pid, signal.SIGSTOP)
    for child in children_of(pid):
        kill_pid(child)
    kill_pid(pid)


def cleanup_leftovers(found, release_path):
    """Cleanup only, runs even on failure: release a blocked sleep shim, kill the helper the test found, and
    remove the handshake folder the test found."""
    open(release_path, "w").close()
    kill_tree_under(found.get("shim", 0))
    kill_pid(found.get("helper", 0))
    if found.get("ready"):
        shutil.rmtree(os.path.dirname(found["ready"]), ignore_errors=True)


class T41_WrapperKilledBetweenReadyAndGo(StageCancelBase):
    def test_T41_wrapper_killed_while_helper_waits_between_ready_and_go(self):
        self.f.stub_easy_setup(STAGE_RAN_BODY)
        # The fixture's sleep is a symlink to /bin/sleep: remove it first, write() would follow the link.
        os.remove(os.path.join(self.f.bin, "sleep"))
        write(os.path.join(self.f.bin, "sleep"), SLEEP_SHIM)
        marks = {name: os.path.join(self.f.tmp, name) for name in ("sleep_started", "release_sleep", "stage_ran")}
        found = {}
        run = self.start_wrapper("t41", extra_env={"VC_TEST_SLEEP_STARTED": marks["sleep_started"],
                                                   "VC_TEST_RELEASE_SLEEP": marks["release_sleep"],
                                                   "VC_TEST_STAGE_RAN": marks["stage_ran"]})
        self.addCleanup(cleanup_leftovers, found, marks["release_sleep"])
        # Wait until the wrapper is blocked in its READY poll, the helper has written READY and holds the lock.
        end = time.time() + 20
        while True:
            self.assertIsNone(run.proc.poll(), "wrapper exited before the helper reached READY\n"
                              + read(run.out_path)[-600:])
            shim_pid = read_int(marks["sleep_started"])
            if shim_pid > 0:
                found["shim"] = shim_pid
            helper = find_lock_helper(run.proc.pid, self.f.lock)
            if helper:
                found.update(helper=helper[0], ready=helper[1])
            if helper and shim_pid > 0 and os.path.exists(helper[1]) and not lock_free(self.f.lock):
                break
            self.assertLess(time.time(), end, "helper never reached READY while the wrapper was blocked\n"
                            + read(run.out_path)[-600:])
            time.sleep(0.02)
        helper_pid, ready, go, argv = helper
        self.assertIn("easy/setup.sh", argv, "the located helper is not the core stage helper:\n" + argv)
        self.assertNotIn("/usr/bin/true", argv, "the located helper is the busy probe, not the core stage")
        self.assertTrue(os.path.exists(ready), "READY must exist before the kill")
        self.assertFalse(os.path.exists(go), "GO exists before the wrapper was killed")
        self.assertFalse(os.path.exists(marks["stage_ran"]), "the stage ran before the wrapper was killed")
        self.assertFalse(lock_free(self.f.lock), "lock helper must hold the lock before the kill")
        # SIGKILL the wrapper (it cannot clean up), then the blocked shim and its sleep child.
        os.kill(run.proc.pid, signal.SIGKILL)
        self.assertEqual(run.proc.wait(timeout=5), -signal.SIGKILL, read(run.out_path)[-600:])
        kill_tree_under(shim_pid)
        # The helper must notice that its parent is gone, exit by itself, and never start the stage.
        violation = None
        end = time.time() + 15
        while pid_alive(helper_pid) and time.time() < end:
            if os.path.exists(marks["stage_ran"]):
                violation = "the stage started after its wrapper was killed"
                break
            time.sleep(0.05)
        out = read(run.out_path)
        self.assertIsNone(violation, (violation or "") + "\n" + out[-600:])
        self.assertFalse(pid_alive(helper_pid), "lock helper still alive 15 s after its wrapper was killed")
        self.assertFalse(os.path.exists(marks["stage_ran"]), "stage marker appeared")
        self.assertTrue(lock_free(self.f.lock), "lock must be free after the helper exits")
        self.assertFalse(os.path.exists(ready), "READY file survived the helper")
        self.assertFalse(os.path.exists(os.path.dirname(ready)), "handshake directory survived the helper")
        self.assertNoBanner(out)
        self.f.check_clean()


class T42_HelperRemovesHandshakeAfterGo(StageCancelBase):
    def test_T42_helper_removes_handshake_files_after_go(self):
        self.f.stub_easy_setup(STAGE_HOLD_BODY)
        marks = {name: os.path.join(self.f.tmp, name) for name in ("stage_ran", "release")}
        found = {}
        run = self.start_wrapper("t42", extra_env={"VC_TEST_STAGE_RAN": marks["stage_ran"],
                                                   "VC_TEST_RELEASE": marks["release"]})
        self.addCleanup(cleanup_leftovers, found, marks["release"])
        end = time.time() + 20
        while not os.path.exists(marks["stage_ran"]):
            self.assertIsNone(run.proc.poll(), "wrapper exited before the stage started\n" + read(run.out_path)[-600:])
            self.assertLess(time.time(), end, "stage never started\n" + read(run.out_path)[-600:])
            time.sleep(0.05)
        helper = find_lock_helper(run.proc.pid, self.f.lock)
        self.assertIsNotNone(helper, "lock helper not found in the process table while the stage runs")
        helper_pid, ready, go, _argv = helper
        found.update(helper=helper_pid, ready=ready)
        handshake = os.path.dirname(ready)
        # GO was consumed (the stage is running). The helper should drop READY, GO and the folder; allow it up to 5 s.
        end = time.time() + 5
        while (os.path.exists(ready) or os.path.exists(go) or os.path.isdir(handshake)) and time.time() < end:
            time.sleep(0.05)
        try:
            listing = sorted(os.listdir(handshake))
        except OSError:
            listing = "missing"
        self.assertFalse(os.path.exists(ready), "READY still present while the stage runs; ls: %s" % listing)
        self.assertFalse(os.path.exists(go), "GO still present after it was consumed; ls: %s" % listing)
        self.assertFalse(os.path.isdir(handshake), "handshake directory still exists while the stage runs; ls: %s"
                         % listing)
        open(marks["release"], "w").close()
        rc = run.proc.wait(timeout=25)
        out = read(run.out_path)
        self.assertEqual(rc, 0, out)
        self.assertBanner(out)
        self.assertTrue(lock_free(self.f.lock), "lock must be free after exit")
        self.f.check_clean()


if __name__ == "__main__":
    unittest.main(verbosity=2)
