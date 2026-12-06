import AppKit

/// Maps the flat `ChimeConfigDTO` fields onto the typed values `PanelBackdrop` consumes.
///
/// Kept out of `CandidatePanel.swift` so the mapping has one home instead of being duplicated
/// across the panel and the mode HUD, which must never drift into different visual languages.
enum CandidateAppearance {
    /// Badge and small-button heights are fixed by the shipped chrome, and the concentric rule
    /// derives the badge radius from how far it sits inside the panel edge.
    static let badgeHeight: CGFloat = 20

    /// Floor for derived inner radii, so a large `paddingV` cannot collapse them to a sharp corner.
    static let innerRadiusFloor: CGFloat = 2

    static func make(from config: ChimeConfigDTO) -> PanelAppearance {
        PanelAppearance(
            material: CandidateMaterialKind(rawValue: config.candidate_material) ?? .vibrancy,
            panelRadius: CGFloat(config.candidate_panel_radius),
            paddingV: CGFloat(config.candidate_padding_v),
            paddingH: CGFloat(config.candidate_padding_h)
        )
    }

    /// An arc cannot exceed half the rect's height, and a continuous curve shoulders `factor` times
    /// wider than the radius it is given. The settings preview and the live panel both clamp through
    /// here; without the shared cap the preview shows roughly double the radius actually drawn.
    static func clampedRadius(_ radius: CGFloat, height: CGFloat, continuous: Bool) -> CGFloat {
        let factor: CGFloat = continuous ? CALayer.cornerCurveExpansionFactor(.continuous) : 1
        let cap = floor(height / (2 * factor))
        return min(max(0, radius), max(0, cap))
    }

    static func cellHeight(fontSize: CGFloat) -> CGFloat {
        ceil(fontSize * 1.48) + 8.0
    }

    static func cellRadius(
        panelRadius: CGFloat,
        paddingV: CGFloat,
        cellHeight: CGFloat,
        continuous: Bool = true
    ) -> CGFloat {
        clampedRadius(
            max(panelRadius - paddingV, innerRadiusFloor),
            height: cellHeight,
            continuous: continuous
        )
    }

    static func badgeRadius(
        panelRadius: CGFloat,
        paddingV: CGFloat,
        cellHeight: CGFloat,
        badgeHeight: CGFloat,
        continuous: Bool = true
    ) -> CGFloat {
        let inset = paddingV + (cellHeight - badgeHeight) / 2
        return clampedRadius(
            max(panelRadius - inset, innerRadiusFloor),
            height: badgeHeight,
            continuous: continuous
        )
    }
}

/// Corner geometry shared by the candidate cells and the badges drawn inside them.
///
/// The radii come from `PanelBackdrop` so the clamp stays in one place, but the layers belong to
/// the host, which is why the corner curve has to be applied here rather than by the backdrop.
struct CornerStyle {
    let cellRadius: CGFloat
    let badgeRadius: CGFloat
    let continuous: Bool

    static let fallback = CornerStyle(cellRadius: 6, badgeRadius: 5, continuous: true)

    func applyCell(to layer: CALayer?) {
        guard let layer else { return }
        layer.cornerRadius = cellRadius
        layer.cornerCurve = continuous ? .continuous : .circular
    }

    func applyBadge(to layer: CALayer?) {
        guard let layer else { return }
        layer.cornerRadius = badgeRadius
        layer.cornerCurve = continuous ? .continuous : .circular
    }
}
