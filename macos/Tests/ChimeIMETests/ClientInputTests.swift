import AppKit
import XCTest
@testable import ChimeIME

final class ClientInputTests: XCTestCase {
    func testClickToFocusIsNotAKey() throws {
        for type: NSEvent.EventType in [.leftMouseDown, .rightMouseDown] {
            let click = try XCTUnwrap(NSEvent.mouseEvent(with: type, location: .zero, modifierFlags: [],
                timestamp: 0, windowNumber: 0, context: nil, eventNumber: 1, clickCount: 1, pressure: 1))
            XCTAssertNil(ChimeKeyInput(click))
        }
    }

    func testModifiersDoNotReadCharactersButKeyDownStillDoes() throws {
        let ctrl = try XCTUnwrap(NSEvent.keyEvent(with: .flagsChanged, location: .zero, modifierFlags: .control,
            timestamp: 0, windowNumber: 0, context: nil, characters: "", charactersIgnoringModifiers: "", isARepeat: false, keyCode: 59))
        let modifier = try XCTUnwrap(ChimeKeyInput(ctrl))
        XCTAssertEqual(modifier.keyCode, 59)
        XCTAssertEqual(modifier.ascii, 0)
        XCTAssertNil(modifier.charactersIgnoringModifiers)
        XCTAssertFalse(modifier.isControlPeriod)
        let n = try XCTUnwrap(NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: [],
            timestamp: 0, windowNumber: 0, context: nil, characters: "n", charactersIgnoringModifiers: "n", isARepeat: false, keyCode: 45))
        XCTAssertEqual(ChimeKeyInput(n)?.ascii, 110)
        XCTAssertEqual(ChimeKeyInput(n)?.charactersIgnoringModifiers, "n")
    }

    func testShiftedBracketsPreserveActualASCIIForCornerQuotes() throws {
        let cases: [(String, UInt16, Bool, UInt8)] = [
            ("[", 0x21, false, 0x5B),
            ("]", 0x1E, false, 0x5D),
            ("{", 0x21, true, 0x7B),
            ("}", 0x1E, true, 0x7D),
        ]
        for (character, keyCode, shifted, ascii) in cases {
            let event = try XCTUnwrap(NSEvent.keyEvent(
                with: .keyDown,
                location: .zero,
                modifierFlags: shifted ? .shift : [],
                timestamp: 0,
                windowNumber: 0,
                context: nil,
                characters: character,
                charactersIgnoringModifiers: character,
                isARepeat: false,
                keyCode: keyCode
            ))
            let input = try XCTUnwrap(ChimeKeyInput(event))
            XCTAssertEqual(input.ascii, ascii)
            XCTAssertEqual(input.keyCode, keyCode)
            XCTAssertEqual(input.flags.contains(.shift), shifted)
            XCTAssertFalse(input.isControlPeriod)
            XCTAssertFalse(input.isCommandShortcut)
            XCTAssertTrue(input.shouldReadSurroundingContext)
        }
    }

    func testCommittingIsNotCancellingTheComposition() {
        XCTAssertEqual(ClientMarkUpdate(previouslyMarked: false, committed: "", preedit: "ni"), .set("ni"))
        XCTAssertEqual(ClientMarkUpdate(previouslyMarked: true, committed: "你", preedit: ""), .none)
        XCTAssertEqual(ClientMarkUpdate(previouslyMarked: true, committed: "你", preedit: "hao"), .set("hao"))
        XCTAssertEqual(ClientMarkUpdate(previouslyMarked: true, committed: "", preedit: ""), .clear)
        XCTAssertEqual(ClientMarkUpdate(previouslyMarked: false, committed: "", preedit: ""), .none)
    }

    func testTier2ConfigAndStatusDecodingBackwardsCompatible() throws {
        let legacyConfig = try JSONDecoder().decode(ChimeConfigDTO.self, from: Data("{}".utf8))
        XCTAssertFalse(legacyConfig.tier2_enabled)
        XCTAssertEqual(legacyConfig.tier2_model_dir, "")
        XCTAssertEqual(legacyConfig.tier2_margin_threshold, 2.2, accuracy: 1e-6)
        XCTAssertEqual(legacyConfig.tier2_alpha, 0.45, accuracy: 1e-6)
        XCTAssertTrue(legacyConfig.neural_ghost_tab)
        XCTAssertTrue(legacyConfig.smart_punct_ghost)

        let tier2JSON = """
        {"tier2_enabled":true,"tier2_model_dir":"/tmp/qwen3-4b","tier2_margin_threshold":4.5,"tier2_alpha":0.75}
        """
        let decoded = try JSONDecoder().decode(ChimeConfigDTO.self, from: Data(tier2JSON.utf8))
        XCTAssertTrue(decoded.tier2_enabled)
        XCTAssertEqual(decoded.tier2_model_dir, "/tmp/qwen3-4b")
        XCTAssertEqual(decoded.tier2_margin_threshold, 4.5, accuracy: 1e-6)
        XCTAssertEqual(decoded.tier2_alpha, 0.75, accuracy: 1e-6)

        let statusJSON = """
        {"scheme":"full","pinyin_keys":10,"word_entries":20,"learned_habits":3,"neural_loaded":true,"tier2_loaded":true,"tier2_model_dir":"/tmp/qwen3-4b"}
        """
        let status = try JSONDecoder().decode(ChimeStatusDTO.self, from: Data(statusJSON.utf8))
        XCTAssertEqual(status.tier2_loaded, true)
        XCTAssertEqual(status.tier2_model_dir, "/tmp/qwen3-4b")

        let legacyStatusJSON = """
        {"scheme":"full","pinyin_keys":10,"word_entries":20,"learned_habits":3,"neural_loaded":true}
        """
        let legacyStatus = try JSONDecoder().decode(ChimeStatusDTO.self, from: Data(legacyStatusJSON.utf8))
        XCTAssertNil(legacyStatus.tier2_loaded)
    }

    func testReleaseManifestDecoupledPackVersionBackwardsCompatible() throws {
        let legacyJSON = """
        {"version":"0.17.1","pkg_sha256":"a","zip_sha256":"b","classics_sha256":"c","tech_sha256":"d"}
        """
        let legacy = try JSONDecoder().decode(ChimeReleaseManifest.self, from: Data(legacyJSON.utf8))
        XCTAssertEqual(legacy.effectivePacksVersion, "0.17.1")
        XCTAssertEqual(legacy.effectivePacksReleaseTag, "v0.17.1")

        let decoupledJSON = """
        {"version":"0.17.2","packs_version":"0.17.1","packs_release_tag":"v0.17.1","pkg_sha256":"a","zip_sha256":"b","classics_sha256":"c","tech_sha256":"d"}
        """
        let decoupled = try JSONDecoder().decode(ChimeReleaseManifest.self, from: Data(decoupledJSON.utf8))
        XCTAssertEqual(decoupled.effectivePacksVersion, "0.17.1")
        XCTAssertEqual(decoupled.effectivePacksReleaseTag, "v0.17.1")
        XCTAssertEqual(decoupled.effectiveBaseModelVersion, "0.17.1")
        XCTAssertFalse(ChimeUpdateManager.isVersionNewer(decoupled.effectivePacksVersion, than: "0.17.1"))

        let fourChannelJSON = """
        {
          "version":"0.19.2",
          "app_zip_url":"https://example.com/Chime-app-v0.19.2-macos-arm64.zip",
          "app_zip_sha256":"lite123",
          "app_zip_bytes":23000000,
          "base_model_version":"0.18.0",
          "base_model_url":"https://example.com/chime-base-model-v0.18.0.zip",
          "base_model_sha256":"base456",
          "base_model_bytes":135000000,
          "packs_version":"0.17.1",
          "packs_release_tag":"v0.17.1",
          "pkg_sha256":"a",
          "zip_sha256":"b",
          "classics_sha256":"c",
          "tech_sha256":"d"
        }
        """
        let fourCh = try JSONDecoder().decode(ChimeReleaseManifest.self, from: Data(fourChannelJSON.utf8))
        XCTAssertEqual(fourCh.app_zip_sha256, "lite123")
        XCTAssertEqual(fourCh.effectiveBaseModelVersion, "0.18.0")
        XCTAssertTrue(ChimeUpdateManager.isVersionNewer(fourCh.effectiveBaseModelVersion, than: "0.17.1"))
    }

    func testUpgradeSelfHealSkipsImkKillWhenHealthy() {
        // Healthy existing upgrade must never trigger destructive imklaunchagent kill.
        XCTAssertFalse(ChimeInputSourceRegistrar.shouldRunDestructiveSelfHeal(
            previousBuild: "30",
            currentBuild: "31",
            isExistingInstall: true,
            isHealthy: true
        ))
        // Broken/blank legacy existing upgrade still self-heals once.
        XCTAssertTrue(ChimeInputSourceRegistrar.shouldRunDestructiveSelfHeal(
            previousBuild: nil,
            currentBuild: "31",
            isExistingInstall: true,
            isHealthy: false
        ))
        // Same build never re-runs.
        XCTAssertFalse(ChimeInputSourceRegistrar.shouldRunDestructiveSelfHeal(
            previousBuild: "31",
            currentBuild: "31",
            isExistingInstall: true,
            isHealthy: false
        ))
        // Fresh first-time install never runs destructive self-heal.
        XCTAssertFalse(ChimeInputSourceRegistrar.shouldRunDestructiveSelfHeal(
            previousBuild: nil,
            currentBuild: "31",
            isExistingInstall: false,
            isHealthy: false
        ))
    }

    func testCommandShortcutsBypassSurroundingContextAndMarkAsCommand() throws {
        let cmdW = try XCTUnwrap(NSEvent.keyEvent(
            with: .keyDown,
            location: .zero,
            modifierFlags: .command,
            timestamp: 0,
            windowNumber: 0,
            context: nil,
            characters: "w",
            charactersIgnoringModifiers: "w",
            isARepeat: false,
            keyCode: 13
        ))
        let cmdInput = try XCTUnwrap(ChimeKeyInput(cmdW))
        XCTAssertTrue(cmdInput.isCommandShortcut)
        XCTAssertFalse(cmdInput.shouldReadSurroundingContext)

        let ctrlPeriod = try XCTUnwrap(NSEvent.keyEvent(
            with: .keyDown,
            location: .zero,
            modifierFlags: .control,
            timestamp: 0,
            windowNumber: 0,
            context: nil,
            characters: ".",
            charactersIgnoringModifiers: ".",
            isARepeat: false,
            keyCode: 0x2F
        ))
        let ctrlInput = try XCTUnwrap(ChimeKeyInput(ctrlPeriod))
        XCTAssertFalse(ctrlInput.isCommandShortcut)
        XCTAssertTrue(ctrlInput.isControlPeriod)
        XCTAssertFalse(ctrlInput.shouldReadSurroundingContext)

        let plainW = try XCTUnwrap(NSEvent.keyEvent(
            with: .keyDown,
            location: .zero,
            modifierFlags: [],
            timestamp: 0,
            windowNumber: 0,
            context: nil,
            characters: "w",
            charactersIgnoringModifiers: "w",
            isARepeat: false,
            keyCode: 13
        ))
        let plainInput = try XCTUnwrap(ChimeKeyInput(plainW))
        XCTAssertFalse(plainInput.isCommandShortcut)
        XCTAssertTrue(plainInput.shouldReadSurroundingContext)
    }

    func testPreferredAsciiKeyboardLayoutIsNonEmpty() {
        let layoutId = ChimeEngineBridge.preferredAsciiKeyboardLayoutID()
        XCTAssertFalse(layoutId.isEmpty)
        XCTAssertTrue(layoutId.contains("keylayout") || layoutId == "com.apple.keylayout.ABC")
    }





    func testMinimalSuffixEditPreservesSharedPrefixAndHandlesDelete() {
        // 1. Multi-sentence `[REWRITE]` touching only sentence 2 leaves sentence 1 untouched!
            from: "先看架构。明天下午三点测发版。",
            to: "先看架构。明天下午四点测发版。"
        )
        XCTAssertEqual(e1.dropUtf16, "三点测发版。".utf16.count)
        XCTAssertEqual(e1.insertSuffix, "四点测发版。")

        // 2. Partial rollback dropping only the last sentence
            from: "先看架构。明天去公园。",
            to: "先看架构。"
        )
        XCTAssertEqual(e2.dropUtf16, "明天去公园。".utf16.count)
        XCTAssertEqual(e2.insertSuffix, "")

        // 3. Full delete (`[REWRITE]` empty)
        XCTAssertEqual(e3.dropUtf16, "机作字体。".utf16.count)
        XCTAssertEqual(e3.insertSuffix, "")

        // 4. Pure append / no-op identical text
        XCTAssertEqual(e4.dropUtf16, 0)
        XCTAssertEqual(e4.insertSuffix, "")
    }
}
