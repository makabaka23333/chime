import AppKit

/// Maps the flat `ChimeConfigDTO` fields onto the typed values `PanelBackdrop` consumes.
///
/// Kept out of `CandidatePanel.swift` so the mapping has one home instead of being duplicated
/// across the panel and the mode HUD, which must never drift into different visual languages.
enum CandidateAppearance {
    /// Badge and small-button heights are fixed by the shipped chrome, and the concentric rule
    /// derives the badge radius from how far it sits inside the panel edge.
    static let badgeHeight: CGFloat = 20

    static func make(from config: ChimeConfigDTO) -> PanelAppearance {
        PanelAppearance(
            material: CandidateMaterialKind(rawValue: config.candidate_material) ?? .vibrancy,
            panelRadius: CGFloat(config.candidate_panel_radius),
            paddingV: CGFloat(config.candidate_padding_v),
            paddingH: CGFloat(config.candidate_padding_h)
        )
    }

    /// 高度预算恒为 height/2：1.5287 是沿边肩部，不是高度。详见 docs/candidate-corner-geometry.md
    static func clampedRadius(_ radius: CGFloat, height: CGFloat) -> CGFloat {
        min(max(0, radius), max(0, floor(height / 2)))
    }

    static func cellHeight(fontSize: CGFloat) -> CGFloat {
        ceil(fontSize * 1.48) + 8.0
    }

    /// 圆角唯一解析入口，宿主与预览共用，内层由夹取后的面板半径派生。详见 docs/candidate-corner-geometry.md
    static func cornerStyle(
        panelRadius: CGFloat,
        paddingV: CGFloat,
        cellHeight: CGFloat,
        continuous: Bool
    ) -> CornerStyle {
        let resolvedPanel = clampedRadius(panelRadius, height: cellHeight + paddingV * 2)
        let badgeInset = paddingV + (cellHeight - badgeHeight) / 2
        return CornerStyle(
            panelRadius: resolvedPanel,
            cellRadius: clampedRadius(resolvedPanel - paddingV, height: cellHeight),
            badgeRadius: clampedRadius(resolvedPanel - badgeInset, height: badgeHeight),
            continuous: continuous
        )
    }
}

/// 面板与内层的圆角几何；`panelRadius` 是夹取后的值，预览借此与宿主同绘三条弧。
struct CornerStyle {
    let panelRadius: CGFloat
    let cellRadius: CGFloat
    let badgeRadius: CGFloat
    let continuous: Bool

    static let fallback = CornerStyle(panelRadius: 11, cellRadius: 6, badgeRadius: 5, continuous: true)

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
