// Records ONE window of the Mac (nothing that lies over it, no notifications) and the microphone, until it gets SIGINT or the time is up.
//   swiftc -O -o ../runs/record record.swift && ../runs/record "part of the window's title" out.mp4 [seconds, 900] [nomic]
// Prints "recording <unix time>" when the first picture is in the file. Needs macOS 15 and the permissions for screen and microphone.
import AppKit
import AVFoundation
import ScreenCaptureKit

final class Recorder: NSObject, SCRecordingOutputDelegate, SCStreamDelegate {
    let over = DispatchSemaphore(value: 0)
    func recordingOutputDidStartRecording(_ o: SCRecordingOutput) { print("recording \(Date().timeIntervalSince1970)"); fflush(stdout) }
    func recordingOutputDidFinishRecording(_ o: SCRecordingOutput) { print("saved"); over.signal() }
    func recordingOutput(_ o: SCRecordingOutput, didFailWithError e: Error) { print("failed: \(e.localizedDescription)"); over.signal() }
    func stream(_ s: SCStream, didStopWithError e: Error) { print("stopped: \(e.localizedDescription)"); over.signal() }      // the window was closed
}

NSApplication.shared.setActivationPolicy(.accessory)      // without an application a command-line program may not talk to the window server
let args = CommandLine.arguments
guard args.count > 2 else { print("record TITLE OUT.mp4 [seconds] [nomic]"); exit(1) }
let rec = Recorder(), limit = args.count > 3 ? Double(args[3]) ?? 900 : 900, mic = !args.contains("nomic")

Task {
    do {
        let all = try await SCShareableContent.excludingDesktopWindows(true, onScreenWindowsOnly: false).windows
        guard let w = all.filter({ ($0.title ?? "").contains(args[1]) && $0.frame.width > 400 }).max(by: { ($0.isOnScreen ? 1 : 0, $0.windowID) < ($1.isOnScreen ? 1 : 0, $1.windowID) }) else { print("no window called \(args[1])"); exit(1) }
        let c = SCStreamConfiguration(), filter = SCContentFilter(desktopIndependentWindow: w), px = Double(filter.pointPixelScale)
        c.width = Int(w.frame.width * px) & ~1; c.height = Int(w.frame.height * px) & ~1
        c.minimumFrameInterval = CMTime(value: 1, timescale: 30); c.showsCursor = true; c.ignoreShadowsSingleWindow = true
        if mic { c.captureMicrophone = true }
        let o = SCRecordingOutputConfiguration(); o.outputURL = URL(fileURLWithPath: args[2]); o.outputFileType = .mp4; o.videoCodecType = .h264
        let s = SCStream(filter: filter, configuration: c, delegate: rec)
        try s.addRecordingOutput(SCRecordingOutput(configuration: o, delegate: rec))
        try await s.startCapture()
        print("window \(w.windowID) \(w.owningApplication?.applicationName ?? "?") \(c.width) x \(c.height)"); fflush(stdout)
        signal(SIGINT, SIG_IGN); signal(SIGTERM, SIG_IGN)
        for sig in [SIGINT, SIGTERM] {
            let src = DispatchSource.makeSignalSource(signal: sig, queue: .global()); src.setEventHandler { Task { try? await s.stopCapture() } }; src.resume(); keep.append(src)
        }
        DispatchQueue.global().asyncAfter(deadline: .now() + limit) { Task { try? await s.stopCapture() } }
    } catch { print("failed: \(error.localizedDescription)"); exit(1) }
}
nonisolated(unsafe) var keep: [DispatchSourceSignal] = []
DispatchQueue.global().async { rec.over.wait(); exit(0) }
NSApplication.shared.run()             // macOS shows its recording symbol from the main thread
