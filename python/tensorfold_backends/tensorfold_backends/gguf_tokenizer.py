"""Encode and decode text with the tokenizer metadata stored in a GGUF file."""

import re

from .errors import UnsupportedDtype

_PIECE = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?\d+| ?[^\s\w]+|\s+")


def bytes_to_unicode():
    """GPT-2's reversible map from a byte to a unicode character."""
    visible = list(range(ord("!"), ord("~") + 1))
    visible += list(range(ord("¡"), ord("¬") + 1))
    visible += list(range(ord("®"), ord("ÿ") + 1))
    mapped = list(visible)
    extra = 0
    for byte in range(256):
        if byte not in visible:
            visible.append(byte)
            mapped.append(256 + extra)
            extra += 1
    return {byte: chr(char) for byte, char in zip(visible, mapped)}


class GGUFTokenizer:
    """BPE over `tokenizer.ggml.tokens` and `tokenizer.ggml.merges`."""

    def __init__(self, metadata):
        self.tokens = list(metadata.get("tokenizer.ggml.tokens") or [])
        self.merges = list(metadata.get("tokenizer.ggml.merges") or [])
        self.types = list(metadata.get("tokenizer.ggml.token_type") or [])
        self.model = str(metadata.get("tokenizer.ggml.model") or "")
        self.bos = metadata.get("tokenizer.ggml.bos_token_id")
        self.eos = metadata.get("tokenizer.ggml.eos_token_id")
        self.add_bos = bool(metadata.get("tokenizer.ggml.add_bos_token", False))
        self.template = metadata.get("tokenizer.chat_template") or ""
        self.vocab = {token: index for index, token in enumerate(self.tokens)}
        self.specials = [token for index, token in enumerate(self.tokens) if self._special(index, token)]
        self.specials.sort(key=len, reverse=True)
        self.ranks = {}
        for index, merge in enumerate(self.merges):
            parts = str(merge).split(" ", 1)
            if len(parts) == 2:
                self.ranks[(parts[0], parts[1])] = index
        self._byte_map = bytes_to_unicode() if self.model in ("gpt2", "llama") else None
        self._byte_unmap = None if self._byte_map is None else {char: byte for byte, char in self._byte_map.items()}

    def _special(self, index, token):
        kind = self.types[index] if index < len(self.types) else 1
        if kind in (3, 4):
            return True
        return token.startswith("<|") and token.endswith("|>")

    def encode(self, text):
        """Token ids for `text`. Raises when the GGUF has no tokenizer table."""
        if not self.tokens:
            raise UnsupportedDtype("GGUF has no tokenizer.ggml.tokens; pass --tokens")
        ids = []
        if self.add_bos and isinstance(self.bos, int):
            ids.append(int(self.bos))
        rest = text
        while rest:
            special = next((token for token in self.specials if rest.startswith(token)), "")
            if special:
                ids.append(self.vocab[special])
                rest = rest[len(special):]
                continue
            match = _PIECE.match(rest)
            piece = rest if match is None else match.group(0)
            if match is not None:
                rest = rest[len(piece):]
            else:
                rest = ""
            ids.extend(self._piece(piece))
        return ids

    def decode(self, ids):
        """Join token ids. Byte tokens `<0xHH>` and the GPT-2 byte map become characters."""
        parts = []
        for index in ids:
            if index < 0 or index >= len(self.tokens):
                continue
            parts.append(self.tokens[index])
        text = "".join(parts)
        text = _BYTE_TOKEN.sub(lambda match: chr(int(match.group(1), 16)), text)
        if self._byte_unmap is not None:
            raw = bytearray()
            ordinary = []
            for char in text:
                if char in self._byte_unmap:
                    if ordinary:
                        raw.extend("".join(ordinary).encode("utf-8"))
                        ordinary = []
                    raw.append(self._byte_unmap[char])
                else:
                    ordinary.append(char)
            if ordinary:
                raw.extend("".join(ordinary).encode("utf-8"))
            text = raw.decode("utf-8", errors="replace")
        return text

    def _piece(self, piece):
        if self._byte_map is not None:
            piece = "".join(self._byte_map[byte] for byte in piece.encode("utf-8"))
        symbols = list(piece)
        while len(symbols) > 1:
            pairs = list(zip(symbols, symbols[1:]))
            best = min(pairs, key=lambda pair: self.ranks.get(pair, 10 ** 9))
            if best not in self.ranks:
                break
            merged = []
            index = 0
            while index < len(symbols):
                if index < len(symbols) - 1 and (symbols[index], symbols[index + 1]) == best:
                    merged.append(symbols[index] + symbols[index + 1])
                    index += 2
                else:
                    merged.append(symbols[index])
                    index += 1
            symbols = merged
        ids = []
        for symbol in symbols:
            if symbol in self.vocab:
                ids.append(self.vocab[symbol])
                continue
            for char in symbol:
                if char in self.vocab:
                    ids.append(self.vocab[char])
                else:
                    ids.append(self.vocab.get(f"<0x{ord(char):02X}>", self.vocab.get("<unk>", 0)))
        return ids


_BYTE_TOKEN = re.compile(r"<0x([0-9A-Fa-f]{2})>")
