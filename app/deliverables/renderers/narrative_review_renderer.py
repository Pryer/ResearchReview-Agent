"""叙述性综述初稿渲染器 (NARRATIVE_REVIEW)。"""

from __future__ import annotations

from app.deliverables.renderers.base_renderer import BaseRenderer
from app.schemas.deliverable_schema import CoreDeliverableType


class NarrativeReviewRenderer(BaseRenderer):
    def __init__(self):
        super().__init__(CoreDeliverableType.NARRATIVE_REVIEW)
