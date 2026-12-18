"""V2 hybrid: DCF-guided Mean Shift refinement, not pure Mean Shift.

Appearance/geometry use video pixels and the initial ROI only. Labels are not
read here. The appearance component is implemented in appearance_model.py.
"""
from correlation_guide import CorrelationGuide
from appearance_model import HistogramAppearanceTracker as AppearanceMeanShift
from tracking_utils import clip_box


class ImprovedMeanShiftTracker(AppearanceMeanShift):
    PARAMS = dict(AppearanceMeanShift.PARAMS, version=2,
                  type="DCF-guided HS/gray Mean Shift hybrid",
                  correlation=CorrelationGuide.PARAMS, appearance_weight=0.2,
                  max_correction_fraction=0.15)

    def __init__(self, frame, box):
        super().__init__(frame, box)
        self.guide = CorrelationGuide(frame, box)

    def update(self, frame):
        if not self.active:
            return None
        prior = self.guide.update(frame)
        self.window = prior
        candidate = super().update(frame)
        if candidate is None:
            if self.guide.quality >= 6:
                self.active = True
                self.window = prior
                return self.window
            return None
        px,py,pw,ph=prior
        x,y,_,_=candidate
        dx=max(-pw*.15,min(pw*.15,x-px))
        dy=max(-ph*.15,min(ph*.15,y-py))
        # The geometry filter evolves independently; appearance correction is
        # bounded and cannot feed back into repeated cumulative box shrinkage.
        self.window=clip_box((px+.2*dx,py+.2*dy,pw,ph),frame.shape)
        return self.window
