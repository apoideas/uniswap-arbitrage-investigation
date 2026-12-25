"""Canonical Uniswap v2/v3/v4 event topic hashes and 256-bit EVM ABI word decoders."""

from __future__ import annotations

# Standard public Keccak-256 event signature hashes (protocol constants, not keys)
T_V2_SWAP = "0xd78ad95fa46c994b6551d0da85fc275fe613ce37657fb8d5e3d130840159d822"
T_V2_SYNC = "0x1c411e9a96e071241c2f21f7726b17ae89e3cab4c78be50e06c903a9fb8bc121"
T_V3_SWAP = "0xc42079f94a6350d7e6235f29174924f928cc2ac818eb64fed8004e115fbcca67"
T_V3_MINT = "0x7a53080ba414158be7ec69b987b5fb7d07dee101fe85488f0853ae16239d0bde"
T_V3_BURN = "0x0c396cd989a39f4459b5fa1aed6a9a8dcdbc45908acfd67e028cd568da98982c"
T_V4_SWAP = "0x40e9cecb9f5f1f1c5b9c97dec2917b7ee92e57ba5563708daca94dd84ad7112f"
T_V4_MOD = "0xf208f4912782fd25c7f114ca3723a2d5dd6f3bcc3ac8db5af63ac85f75769996"


def _clean_hex(s: str | None) -> str:
    if not s:
        return ""
    return s[2:] if s.startswith(("0x", "0X")) else s


def word_uint(hex_body: str, word_idx: int) -> int:
    chunk = hex_body[word_idx * 64 : (word_idx + 1) * 64]
    return int(chunk, 16) if chunk else 0


def word_int(hex_body: str, word_idx: int) -> int:
    val = word_uint(hex_body, word_idx)
    return val - (1 << 256) if val >= (1 << 255) else val
