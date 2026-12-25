// Body joints of every photo, found on this Mac by Apple's Vision framework. Nothing leaves the machine.
// The image is first cropped to the masked person (boxes from photofit.py --boxes), so that nobody else is picked.
//   swiftc -O pose.swift -o work/pose && work/pose "<photo folder>" work/boxes.json work/poses_0.json [part of] [parts]
import Foundation
import Vision
import ImageIO

let root = URL(fileURLWithPath: CommandLine.arguments[1])
var out: [String: Any] = [:]
let fm = FileManager.default
let boxes = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[2]))) as! [String: [Double]]
let part = CommandLine.arguments.count > 5 ? (Int(CommandLine.arguments[4])!, Int(CommandLine.arguments[5])!) : (0, 1)
var count = 0
for set in try fm.contentsOfDirectory(atPath: root.path).sorted() {
  let dir = root.appendingPathComponent(set).appendingPathComponent("img")
  guard let files = try? fm.contentsOfDirectory(atPath: dir.path) else { continue }
  for f in files.sorted() where !f.hasPrefix(".") {
    guard let src = CGImageSourceCreateWithURL(dir.appendingPathComponent(f) as CFURL, nil), let full = CGImageSourceCreateImageAtIndex(src, 0, nil) else { continue }
    count += 1
    guard count % part.1 == part.0 else { continue }
    let b = boxes["\(set)/\(f)"] ?? [0, 0, 1, 1]
    let fw = Double(full.width), fh = Double(full.height)
    let rect = CGRect(x: b[0] * fw, y: b[1] * fh, width: (b[2] - b[0]) * fw, height: (b[3] - b[1]) * fh).integral
    guard let img = full.cropping(to: rect) else { continue }
    let ox = Double(max(rect.origin.x, 0)), oy = Double(max(rect.origin.y, 0))
    let r2 = VNDetectHumanBodyPoseRequest(), r3 = VNDetectHumanBodyPose3DRequest()
    let h = VNImageRequestHandler(cgImage: img, orientation: .up)
    var e: [String: Any] = ["w": full.width, "h": full.height]
    try? h.perform([r2])
    let w = Double(img.width), hh = Double(img.height)
    // the largest person
    let best = (r2.results ?? []).max { a, b in
      let s = { (o: VNHumanBodyPoseObservation) -> Double in (try? o.recognizedPoints(.all).values.filter { $0.confidence > 0.2 }.map { Double($0.location.y) })?.reduce((1.0, 0.0)) { (min($0.0, $1), max($0.1, $1)) }.1 ?? 0 }
      return s(a) < s(b)
    }
    if let o = best, let p = try? o.recognizedPoints(.all) {
      e["p2"] = Dictionary(uniqueKeysWithValues: p.map { ($0.key.rawValue.rawValue, [ox + Double($0.value.location.x) * w, oy + (1 - Double($0.value.location.y)) * hh, Double($0.value.confidence)]) })
    }
    try? h.perform([r3])
    if let o = r3.results?.first {
      var j: [String: [Float]] = [:]
      for n in o.availableJointNames { if let q = try? o.recognizedPoint(n) { let c = q.position.columns.3; j[n.rawValue.rawValue] = [c.x, c.y, c.z] } }
      let c = o.cameraOriginMatrix
      e["p3"] = j
      e["cam"] = [[c.columns.0.x, c.columns.0.y, c.columns.0.z], [c.columns.1.x, c.columns.1.y, c.columns.1.z], [c.columns.2.x, c.columns.2.y, c.columns.2.z], [c.columns.3.x, c.columns.3.y, c.columns.3.z]]
    }
    out["\(set)/\(f)"] = e
  }
}
try JSONSerialization.data(withJSONObject: out).write(to: URL(fileURLWithPath: CommandLine.arguments[3]))
print("\(out.count) photos")
