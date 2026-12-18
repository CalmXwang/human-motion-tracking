"""V2 adaptive discriminative template tracker, not the old NCC scale search."""
import cv2

from correlation_guide import CorrelationGuide


class ImprovedTemplateTracker:
    PARAMS = dict(version=2, type="online HOG/intensity/Lab correlation filter",
                  correlation=CorrelationGuide.PARAMS)

    def __init__(self, frame, box):
        self.guide = CorrelationGuide(frame, box)
        self.window = tuple(box)
        x,y,w,h=box
        self.active = bool(cv2.cvtColor(frame[y:y+h,x:x+w],cv2.COLOR_BGR2GRAY).std()>0)

    def update(self, frame):
        if not self.active:
            return None
        self.window = self.guide.update(frame)
        return self.window
