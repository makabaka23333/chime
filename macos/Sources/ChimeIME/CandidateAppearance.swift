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
            coupling: RadiusCouplingKind(rawValue: config.candidate_radius_coupling) ?? .independent,
            panelRadius: CGFloat(config.candidate_panel_radius),
            cellRadius: CGFloat(config.candidate_cell_radius),
            badgeRadius: CGFloat(config.candidate_badge_radius),
            paddingV: CGFloat(config.candidate_padding_v),
            paddingH: CGFloat(config.candidate_padding_h),
            cellPadding: CGFloat(config.candidate_cell_padding)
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
