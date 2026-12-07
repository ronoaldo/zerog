"""Unit tests for zerog.attachments and multimodal CLI flags."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from zerog.attachments import (
    build_chat_payload,
    extract_inline_attachments,
    is_supported_attachment,
    merge_attachments,
)
from zerog.cli import build_parser


class TestAttachments(unittest.TestCase):
    def test_supported_extensions(self) -> None:
        self.assertTrue(is_supported_attachment(Path("shot.PNG")))
        self.assertTrue(is_supported_attachment(Path("doc.pdf")))
        self.assertFalse(is_supported_attachment(Path("notes.txt")))

    def test_extract_inline_and_merge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img1 = root / "a.png"
            img2 = root / "b.jpg"
            pdf = root / "spec.pdf"
            txt = root / "note.txt"
            for f in (img1, img2, pdf, txt):
                f.write_bytes(b"dummy")

            prompt = f"Compare @a.png and @{img2} with @spec.pdf, ignore @missing.png and @note.txt"
            extracted = extract_inline_attachments(prompt, base_dir=root)
            self.assertEqual(extracted, [img1.resolve(), img2.resolve(), pdf.resolve()])

            merged = merge_attachments([img1], extracted)
            self.assertEqual(merged, [img1.resolve(), img2.resolve(), pdf.resolve()])

    def test_build_chat_payload_plain_text(self) -> None:
        self.assertEqual(build_chat_payload("hello", []), "hello")

    def test_cli_repeatable_image_attach_flags(self) -> None:
        args = build_parser().parse_args(
            ["--image", "a.png", "--attach", "b.pdf", "-p", "describe"]
        )
        self.assertEqual(args.attachments, [Path("a.png"), Path("b.pdf")])


if __name__ == "__main__":
    unittest.main()
