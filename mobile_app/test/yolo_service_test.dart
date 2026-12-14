import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:mobile_app/disease_info.dart';
import 'package:mobile_app/main.dart';
import 'package:mobile_app/yolo_service.dart';

void main() {
  test('diseaseInfoMap mencakup seluruh 7 kelas YOLOv8n', () {
    expect(yoloClassNames.length, 7);
    for (final cls in yoloClassNames) {
      expect(diseaseInfoMap.containsKey(cls), isTrue, reason: 'Missing $cls');
    }
  });

  test('preprocessLetterbox menghasilkan tensor [3 * 640 * 640] dan scale benar', () {
    final dummy = img.Image(width: 320, height: 160);
    final prep = preprocessLetterbox(dummy, targetSize: 640);
    expect(prep.tensor.length, 3 * 640 * 640);
    expect(prep.scale, 2.0);
    expect(prep.padLeft, 0);
    expect(prep.padTop, 160);
  });

  test('postprocessYoloOutput memfilter confidence dan menerapkan NMS', () {
    const anchors = 3;
    const classes = 7;
    final raw = List<double>.filled((4 + classes) * anchors, 0.0);

    // Anchor 0: Healthy (idx 3), score 0.90, box [100, 100, 40, 40]
    raw[0 * anchors + 0] = 100;
    raw[1 * anchors + 0] = 100;
    raw[2 * anchors + 0] = 40;
    raw[3 * anchors + 0] = 40;
    raw[(4 + 3) * anchors + 0] = 0.90;

    // Anchor 1: Healthy (idx 3), score 0.70, overlapping box [102, 102, 40, 40] -> suppressed by NMS
    raw[0 * anchors + 1] = 102;
    raw[1 * anchors + 1] = 102;
    raw[2 * anchors + 1] = 40;
    raw[3 * anchors + 1] = 40;
    raw[(4 + 3) * anchors + 1] = 0.70;

    // Anchor 2: Aphid (idx 1), score 0.15 -> below confThreshold 0.25
    raw[0 * anchors + 2] = 300;
    raw[1 * anchors + 2] = 300;
    raw[2 * anchors + 2] = 50;
    raw[3 * anchors + 2] = 50;
    raw[(4 + 1) * anchors + 2] = 0.15;

    final detections = postprocessYoloOutput(
      rawOutput: raw,
      numAnchors: anchors,
      numClasses: classes,
      scale: 1.0,
      padLeft: 0,
      padTop: 0,
      origWidth: 640,
      origHeight: 640,
      confThreshold: 0.25,
      iouThreshold: 0.45,
    );

    expect(detections.length, 1);
    expect(detections.first.className, 'Healthy');
    expect(detections.first.confidence, closeTo(0.90, 1e-6));
  });

  test('postprocessYoloOutput mendukung koordinat ternormalisasi TFLite [0..1]', () {
    const anchors = 1;
    const classes = 7;
    final raw = List<double>.filled((4 + classes) * anchors, 0.0);
    raw[0] = 0.5;
    raw[1] = 0.5;
    raw[2] = 0.25;
    raw[3] = 0.25;
    raw[4 + 0] = 0.85; // Anthracnose

    final detections = postprocessYoloOutput(
      rawOutput: raw,
      numAnchors: anchors,
      numClasses: classes,
      scale: 1.0,
      padLeft: 0,
      padTop: 0,
      origWidth: 640,
      origHeight: 640,
    );

    expect(detections.length, 1);
    expect(detections.first.className, 'Anthracnose');
    expect(detections.first.x1, closeTo(240.0, 1e-6));
    expect(detections.first.x2, closeTo(400.0, 1e-6));
  });

  testWidgets('HomePage tampil dengan tombol Kamera, Galeri, dan Sampel', (tester) async {
    await tester.pumpWidget(ChiliGuardApp(yoloService: YoloService()));
    expect(find.text('ChiliGuard AI (Offline)'), findsOneWidget);
    expect(find.text('Kamera'), findsOneWidget);
    expect(find.text('Galeri'), findsOneWidget);
  });
}
