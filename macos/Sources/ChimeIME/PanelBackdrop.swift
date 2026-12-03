import AppKit
import QuartzCore

/// Backdrop material for the floating candidate panel. `glass` needs macOS 26 and degrades to vibrancy below it.
public enum CandidateMaterialKind: String, CaseIterable, Identifiable, Sendable {
    case vibrancy
    case glass

    public var id: String { rawValue }

    public var label: String {
        switch self {
        case .vibrancy: return "毛玻璃"
        case .glass: return "液态玻璃"
        }
    }

    public var isGlassSupported: Bool {
        guard self == .glass else { return true }
        if #available(macOS 26.0, *) { return true }
        return false
    }
}

/// How the cell and badge radii relate to the panel radius.
public enum RadiusCouplingKind: String, CaseIterable, Identifiable, Sendable {
    /// Three independent dials; reproduces the v0.26.0 look.
    case independent
    /// Inner radii derived as `panelRadius - inset`, the Apple HIG concentric-arc rule.
    case concentric

    public var id: String { rawValue }

    public var label: String {
        switch self {
        case .independent: return "独立"
        case .concentric: return "同心"
        }
    }
}

/// Tuning dials for `PanelBackdrop`. Defaults reproduce the v0.26.0 chrome.
public struct PanelAppearance: Equatable, Sendable {
    public var material: CandidateMaterialKind
    public var coupling: RadiusCouplingKind
    public var panelRadius: CGFloat
    public var cellRadius: CGFloat
    public var badgeRadius: CGFloat
    public var paddingV: CGFloat
    public var paddingH: CGFloat
    public var cellPadding: CGFloat
    public var continuousCorners: Bool
    public var bleedMargin: CGFloat
    public var shadowEnabled: Bool
    /// The mode HUD uses a darker vibrancy than the candidate panel; a Bool keeps this `Sendable`.
    public var usesHUDMaterial: Bool

    public static let `default` = PanelAppearance()

    public init(
        material: CandidateMaterialKind = .vibrancy,
        coupling: RadiusCouplingKind = .independent,
        panelRadius: CGFloat = 11,
        cellRadius: CGFloat = 6,
        badgeRadius: CGFloat = 5,
        paddingV: CGFloat = 7,
        paddingH: CGFloat = 10,
        cellPadding: CGFloat = 7,
        continuousCorners: Bool = true,
        bleedMargin: CGFloat = 12,
        shadowEnabled: Bool = true,
        usesHUDMaterial: Bool = false
    ) {
        self.material = material
        self.coupling = coupling
        self.panelRadius = panelRadius
        self.cellRadius = cellRadius
        self.badgeRadius = badgeRadius
        self.paddingV = paddingV
        self.paddingH = paddingH
        self.cellPadding = cellPadding
        self.continuousCorners = continuousCorners
        self.bleedMargin = bleedMargin
        self.shadowEnabled = shadowEnabled
        self.usesHUDMaterial = usesHUDMaterial
    }
}

/// Transparent window-filling container. Kept autoresizing so it tracks the window frame.
@MainActor
private final class BleedContainer: NSView {
    weak var owner: PanelBackdrop?

    override func layout() {
        super.layout()
        owner?.containerDidLayout()
    }
}

/// Owns the panel chrome: a bleed container, the material backdrop, and the tint overlay.
@MainActor
public final class PanelBackdrop {
    private enum BackdropKind { case glass, vibrancy, opaque }

    private struct ChromeState: Equatable {
        var appearance: PanelAppearance
        var radius: CGFloat
        var tint: NSColor?
        var border: NSColor?
    }

    private enum Metrics {
        static let borderWidth: CGFloat = 0.75
        static let borderAlpha: CGFloat = 0.35
        static let innerRadiusFloor: CGFloat = 2.0
    }

    private let bleedContainer = BleedContainer()
    private var backdrop: NSView?
    private var backdropConstraints: [NSLayoutConstraint] = []
    private var tintOverlay: NSView?
    private var contentHost: NSView?
    private var tintColor: NSColor?
    private var borderColor: NSColor?
    /// Kept only so `deinit` can remove the block; the token is main-actor-only but not `Sendable`.
    private nonisolated(unsafe) var accessibilityObserver: NSObjectProtocol?

    private var appearance: PanelAppearance
    /// Last chrome actually written, so repeated layout passes do not re-render the glass.
    private var appliedChrome: ChromeState?

    /// Backdrop height read from the container bounds, so it never depends on subview layout timing.
    private var contentHeight: CGFloat { max(0, bleedContainer.bounds.height - bleedInset * 2) }

    deinit {
        if let accessibilityObserver {
            NSWorkspace.shared.notificationCenter.removeObserver(accessibilityObserver)
        }
    }

    public init(appearance: PanelAppearance) {
        self.appearance = appearance
        bleedContainer.owner = self
        accessibilityObserver = NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.accessibilityDisplayOptionsDidChangeNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated { self?.rebuild() }
        }
        rebuild()
    }

    /// Fired from the container's `layout()`; re-clamps the radius against the new window height.
    fileprivate func containerDidLayout() {
        applyChrome()
    }

    /// Set as the host window's `contentView`. Never disable its autoresizing.
    public var container: NSView { bleedContainer }

    public func update(_ appearance: PanelAppearance) {
        let previousKind = backdropKind
        self.appearance = appearance
        guard backdropKind == previousKind else {
            rebuild()
            return
        }
        applyBleed()
        applyChrome()
    }

    public func install(contentHost host: NSView) {
        if let existing = contentHost, existing !== host {
            existing.removeFromSuperview()
        }
        self.contentHost = host
        attachContentHost()
        applyChrome()
    }

    /// Window margin the backdrop is inset by; non-zero only while glass actually renders.
    public var bleedInset: CGFloat {
        backdropKind == .glass ? appearance.bleedMargin : 0
    }

    public func windowSize(forContentSize size: NSSize) -> NSSize {
        let inset = bleedInset
        return NSSize(width: ceil(size.width) + inset * 2, height: ceil(size.height) + inset * 2)
    }

    /// Glass brings its own lit edge, so the solid window shadow would read as a fake dark plate.
    public var shouldSuppressWindowShadow: Bool { backdropKind == .glass }

    /// The material as actually rendered; `glass` reports `vibrancy` on macOS below 26.
    public var effectiveMaterial: CandidateMaterialKind {
        appearance.material == .glass && glassAvailable ? .glass : .vibrancy
    }

    /// For `rootStack.edgeInsets`; the bleed margin is not part of it.
    public var contentInsets: NSEdgeInsets {
        NSEdgeInsets(
            top: appearance.paddingV,
            left: appearance.paddingH,
            bottom: appearance.paddingV,
            right: appearance.paddingH
        )
    }

    public func applyTint(_ color: NSColor?) {
        applyChromeColors(tint: color, border: borderColor)
    }

    /// Tint and border come from the host theme; a nil border falls back to the system separator.
    public func applyChromeColors(tint: NSColor?, border: NSColor?) {
        tintColor = tint
        borderColor = border
        applyChrome()
    }

    // MARK: - Resolved geometry (read-only; clamping is never written back)

    public func resolvedPanelRadius(contentHeight: CGFloat) -> CGFloat {
        clamped(appearance.panelRadius, height: contentHeight, factor: panelRadiusFactor)
    }

    public func resolvedCellRadius(cellHeight: CGFloat) -> CGFloat {
        let base: CGFloat
        switch appearance.coupling {
        case .independent:
            base = appearance.cellRadius
        case .concentric:
            // Derived radii read the dialed panel radius, never the height-clamped one.
            base = max(appearance.panelRadius - appearance.paddingV, Metrics.innerRadiusFloor)
        }
        return clamped(base, height: cellHeight, factor: layerRadiusFactor)
    }

    public func resolvedBadgeRadius(cellHeight: CGFloat, badgeHeight: CGFloat) -> CGFloat {
        let base: CGFloat
        switch appearance.coupling {
        case .independent:
            base = appearance.badgeRadius
        case .concentric:
            let inset = appearance.paddingV + (cellHeight - badgeHeight) / 2
            base = max(appearance.panelRadius - inset, Metrics.innerRadiusFloor)
        }
        return clamped(base, height: badgeHeight, factor: layerRadiusFactor)
    }

    // MARK: - Backdrop construction

    private var glassAvailable: Bool {
        if #available(macOS 26.0, *) { return true }
        return false
    }

    private var backdropKind: BackdropKind {
        if NSWorkspace.shared.accessibilityDisplayShouldReduceTransparency { return .opaque }
        return effectiveMaterial == .glass ? .glass : .vibrancy
    }

    private func rebuild() {
        detachContentHost()
        tintOverlay?.removeFromSuperview()
        tintOverlay = nil
        backdrop?.removeFromSuperview()
        appliedChrome = nil

        let view = makeBackdrop()
        view.translatesAutoresizingMaskIntoConstraints = false
        backdrop = view
        bleedContainer.addSubview(view)

        NSLayoutConstraint.deactivate(backdropConstraints)
        let inset = bleedInset
        backdropConstraints = [
            view.leadingAnchor.constraint(equalTo: bleedContainer.leadingAnchor, constant: inset),
            view.trailingAnchor.constraint(equalTo: bleedContainer.trailingAnchor, constant: -inset),
            view.topAnchor.constraint(equalTo: bleedContainer.topAnchor, constant: inset),
            view.bottomAnchor.constraint(equalTo: bleedContainer.bottomAnchor, constant: -inset)
        ]
        NSLayoutConstraint.activate(backdropConstraints)

        attachContentHost()
        applyChrome()
    }

    private func makeBackdrop() -> NSView {
        switch backdropKind {
        case .glass:
            if #available(macOS 26.0, *) { return NSGlassEffectView() }
            return makeVibrancyBackdrop()
        case .vibrancy:
            return makeVibrancyBackdrop()
        case .opaque:
            let plain = NSView()
            plain.wantsLayer = true
            plain.layer?.masksToBounds = true
            return plain
        }
    }

    private func makeVibrancyBackdrop() -> NSView {
        let vibrancy = NSVisualEffectView()
        vibrancy.material = appearance.usesHUDMaterial ? .hudWindow : .popover
        vibrancy.blendingMode = .behindWindow
        vibrancy.state = .active
        vibrancy.wantsLayer = true
        vibrancy.layer?.masksToBounds = true
        vibrancy.layer?.borderWidth = Metrics.borderWidth

        let overlay = NSView()
        overlay.wantsLayer = true
        overlay.translatesAutoresizingMaskIntoConstraints = false
        vibrancy.addSubview(overlay)
        NSLayoutConstraint.activate([
            overlay.leadingAnchor.constraint(equalTo: vibrancy.leadingAnchor),
            overlay.trailingAnchor.constraint(equalTo: vibrancy.trailingAnchor),
            overlay.topAnchor.constraint(equalTo: vibrancy.topAnchor),
            overlay.bottomAnchor.constraint(equalTo: vibrancy.bottomAnchor)
        ])
        tintOverlay = overlay
        return vibrancy
    }

    /// Re-hosts the content view without touching its subviews; only the host moves, never its content.
    private func attachContentHost() {
        guard let host = contentHost, let backdrop else { return }
        host.translatesAutoresizingMaskIntoConstraints = false
        host.removeFromSuperview()

        if #available(macOS 26.0, *), let glass = backdrop as? NSGlassEffectView {
            glass.contentView = host
            return
        }

        backdrop.addSubview(host)
        NSLayoutConstraint.activate([
            host.leadingAnchor.constraint(equalTo: backdrop.leadingAnchor),
            host.trailingAnchor.constraint(equalTo: backdrop.trailingAnchor),
            host.topAnchor.constraint(equalTo: backdrop.topAnchor),
            host.bottomAnchor.constraint(equalTo: backdrop.bottomAnchor)
        ])
    }

    private func detachContentHost() {
        if #available(macOS 26.0, *), let glass = backdrop as? NSGlassEffectView {
            glass.contentView = nil
        }
        contentHost?.removeFromSuperview()
    }

    private func applyBleed() {
        let inset = bleedInset
        for constraint in backdropConstraints {
            switch constraint.firstAttribute {
            case .leading, .top: constraint.constant = inset
            case .trailing, .bottom: constraint.constant = -inset
            default: break
            }
        }
    }

    private func applyChrome() {
        guard let backdrop else { return }
        let radius = resolvedPanelRadius(contentHeight: contentHeight)
        let state = ChromeState(appearance: appearance, radius: radius, tint: tintColor, border: borderColor)
        guard state != appliedChrome else { return }
        appliedChrome = state
        let curve: CALayerCornerCurve = appearance.continuousCorners ? .continuous : .circular
        let tint = state.tint
        let stroke = (state.border ?? NSColor.separatorColor.withAlphaComponent(Metrics.borderAlpha))

        backdrop.effectiveAppearance.performAsCurrentDrawingAppearance {
            if #available(macOS 26.0, *), let glass = backdrop as? NSGlassEffectView {
                // Glass has no border concept and always draws its own lit edge; tint is the only coloring hook.
                glass.style = .regular
                glass.cornerRadius = radius
                glass.tintColor = tint
                if #available(macOS 27.0, *) {
                    glass.effectIsInteractive = false
                }
            } else if let vibrancy = backdrop as? NSVisualEffectView {
                vibrancy.layer?.cornerRadius = radius
                vibrancy.layer?.cornerCurve = curve
                vibrancy.layer?.borderColor = stroke.cgColor
                tintOverlay?.layer?.backgroundColor = (tint ?? .clear).cgColor
            } else {
                backdrop.layer?.cornerRadius = radius
                backdrop.layer?.cornerCurve = curve
                backdrop.layer?.borderWidth = Metrics.borderWidth
                backdrop.layer?.borderColor = stroke.cgColor
                backdrop.layer?.backgroundColor = NSColor.windowBackgroundColor.cgColor
            }
        }
    }

    // MARK: - Corner math

    /// A rect cannot show an arc taller than half its height; a continuous curve costs `factor` times that.
    private func clamped(_ radius: CGFloat, height: CGFloat, factor: CGFloat) -> CGFloat {
        let cap = floor(height / (2 * factor))
        return min(max(0, radius), max(0, cap))
    }

    /// Glass has no `cornerCurve` and always draws its own continuous shape, so its budget stays `height / 2`.
    private var panelRadiusFactor: CGFloat {
        backdropKind == .glass ? 1 : layerRadiusFactor
    }

    /// Host-drawn cells and badges follow the continuous-curve toggle, unlike glass.
    private var layerRadiusFactor: CGFloat {
        appearance.continuousCorners ? CALayer.cornerCurveExpansionFactor(.continuous) : 1
    }
}
