import os
import subprocess
import sys

from watchreel.native import drop_objc_duplicates

WARNING = (
    "objc[71451]: Class AVFFrameReceiver is implemented in both /x/av/.dylibs/libavdevice.63.dylib (0x1091d83a8) "
    "and /x/cv2/.dylibs/libavdevice.63.dylib (0x113da4328). This may cause spurious casting failures and mysterious "
    "crashes. One of the duplicates must be removed or renamed.\n"
)


def test_only_duplicate_class_warnings_are_dropped():
    text = WARNING + "watchreel: stage ocr\n" + WARNING.replace("AVFFrameReceiver", "AVFAudioReceiver") + "real error\n"
    assert drop_objc_duplicates(text) == "watchreel: stage ocr\nreal error\n"


def test_stderr_inside_the_block_is_passed_on():
    # Whatever else is written to the stderr descriptor while a library loads still reaches it.
    code = (
        "import os, sys\n"
        "from watchreel.native import quiet_objc_duplicates\n"
        "with quiet_objc_duplicates():\n"
        f"    os.write(2, {WARNING!r}.encode())\n"
        "    os.write(2, b'kept\\n')\n"
        "    print('from python', file=sys.stderr)\n"
        "print('after', file=sys.stderr)\n"
    )
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env={**os.environ})
    expected = "kept\nfrom python\nafter\n" if sys.platform == "darwin" else WARNING + "kept\nfrom python\nafter\n"
    assert run.stderr == expected
