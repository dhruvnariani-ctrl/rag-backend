"""V2-only context assembly for independent image OCR evidence."""
from __future__ import annotations

from typing import Any, Iterable

from context_assembler import (
    AssembledContext,
    ContextAssembler,
    Member,
    Part,
    Section,
    _remove_once,
)
from series_expander import SERIES_LABEL, run_label


class ContextAssemblerV2(ContextAssembler):
    """Assemble text, OCR, or mixed evidence without treating OCR as a chunk."""

    def _originals(self, chunk_id: str, document: str) -> list[str]:
        """Rows of a continued table carry the label of their run."""

        lines = super()._originals(chunk_id, document)
        label = run_label(self.graph, document, chunk_id)

        if not label:
            return lines

        lines = list(lines)
        lines.insert(1 if lines and lines[0].startswith("Document:") else 0, label)

        return lines

    def _sections(self, ids, rest, document, label):
        """A continued-table block keeps document order, one section per run."""

        if not str(label).startswith(SERIES_LABEL):
            return super()._sections(ids, rest, document, label)

        sections: list[Section] = []
        current: Section | None = None

        for chunk_id in ids:
            head = run_label(self.graph, document, chunk_id)
            lines = rest[chunk_id]

            if head and head in lines:
                if current is None or current.header != [head]:
                    current = Section(header=[head], members=[])
                    sections.append(current)

                current.members.append(
                    Member(chunk_id, document, _remove_once(lines, [head]))
                )
            else:
                if current is None or current.header:
                    current = Section(header=[], members=[])
                    sections.append(current)

                current.members.append(Member(chunk_id, document, list(lines)))

        return sections, False

    @staticmethod
    def _get(item: Any, key: str, default: Any = None) -> Any:
        if isinstance(item, dict):
            return item.get(key, default)
        return getattr(item, key, default)

    def assemble_v2(
        self,
        expansion: Any,
        analysis: Any = None,
        image_evidence: Iterable[Any] = (),
        *,
        ocr_only: bool = False,
    ) -> AssembledContext:
        # OCR-only must not touch the graph-backed/base assembler at all.
        if ocr_only:
            base = AssembledContext(
                parts=[],
                blocks=[],
                references={},
                warning_legend={},
                stats={"chunks": 0, "documents": [], "blocks": 0, "parts": 0,
                       "tokens_final": 0, "counter_method": self.counter.method},
                verification={"lossless": True, "chunks_expected": 0,
                            "chunks_present": 0, "missing": [],
                            "duplicates": [], "mismatched": []},
                warnings=[],
            )
        else:
            base = super().assemble(expansion, analysis)

        matches = list(image_evidence or [])
        refs = dict(base.references)
        blocks: list[str] = []
        # OCR-only refs begin at 1 because all text refs are discarded.
        next_ref = 1 if ocr_only else max(refs, default=0) + 1
        accepted: list[int] = []

        for item in matches:
            asset = str(self._get(item, "asset_id", "") or "").strip()
            document = str(self._get(item, "document", "") or "").strip()
            ocr = str(self._get(item, "ocr_text", self._get(item, "text", "")) or "").strip()
            if not asset or not document or not ocr:
                continue

            score = float(self._get(item, "combined_score", self._get(item, "score", 0.0)) or 0.0)
            semantic = float(self._get(item, "semantic_score", 0.0) or 0.0)
            refno = next_ref
            next_ref += 1

            refs[refno] = {
                "number": refno,
                "evidence_type": "image_ocr",
                "asset_id": asset,
                "document": document,
                "ocr_text": ocr,
                "ocr_score": score,
                "ocr_semantic_score": semantic,
                "chunk_ids": [],
                "chunk_id": None,
                "locator": {},
                "flags": ["OCR-derived; image semantics not independently verified"],
                "images": [{"image_id": asset, "association_verified": False}],
            }
            # Scores stay in the reference metadata; they are not prompt text.
            blocks.append(
                f"== [{document}] IMAGE [{refno}]: text read by OCR from an "
                f"image shown to the user (image id: {asset})\n"
                f"The lines below are separate labels and values read from "
                f"the image, in no guaranteed order, and may contain "
                f"recognition errors.\n"
                f"{ocr}\n[{refno}]"
            )
            accepted.append(refno)

        if not accepted:
            base.stats["image_ocr_assets"] = 0
            base.stats["ocr_only_mode"] = False
            return base

        ocr_block = "\n\n".join(blocks)
        if ocr_only:
            # The only prompt evidence is OCR; no graph/chunk context is assembled.
            tokens = self.counter.count(ocr_block)
            base.parts = [Part(1, ocr_block, tokens, accepted)]
            base.references = {number: refs[number] for number in accepted}
            base.blocks = []
            base.stats["tokens_final"] = tokens
            base.stats["parts"] = 1
        else:
            base.parts = [
                Part(
                    part.index,
                    part.text + "\n\n" + ocr_block,
                    self.counter.count(part.text + "\n\n" + ocr_block),
                    list(dict.fromkeys(part.refs + accepted)),
                )
                for part in base.parts
            ]
            base.references = refs
            base.stats["tokens_final"] = sum(part.tokens for part in base.parts)

        base.stats["image_ocr_assets"] = len(accepted)
        base.stats["ocr_only_mode"] = bool(ocr_only)
        base.stats["ocr_reference_numbers"] = accepted
        base.stats["parts"] = len(base.parts)
        return base
