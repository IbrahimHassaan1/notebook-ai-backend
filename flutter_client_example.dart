// Minimal client for the three endpoints, matching the schemas in
// app/schemas.py. Not a full package -- drop into your notebook app and
// adapt the base URL / error handling to your needs.
//
// Typical call sequence from the canvas:
//   1. User finishes a line -> crop that line's ink to a PNG, get its bbox
//      in page coordinates -> recognizeLine()
//   2. User taps "Make study notes" on a page -> gather that page's
//      recognized Elements -> structurePage()
//   3. User taps "Export" -> generateDocument() with the markdown from (2)

import 'dart:convert';
import 'dart:typed_data';
import 'package:http/http.dart' as http;

class NotebookAIClient {
  NotebookAIClient(this.baseUrl);
  final String baseUrl;

  Future<Map<String, dynamic>> recognizeLine({
    required Uint8List pngBytes,
    required double x,
    required double y,
    required double width,
    required double height,
    bool invert = false,
  }) async {
    final resp = await http.post(
      Uri.parse('$baseUrl/recognize'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({
        'image_base64': base64Encode(pngBytes),
        'bbox': {'x': x, 'y': y, 'width': width, 'height': height},
        'invert': invert,
      }),
    );
    if (resp.statusCode != 200) {
      throw Exception('recognize failed: ${resp.statusCode} ${resp.body}');
    }
    return jsonDecode(resp.body) as Map<String, dynamic>;
    // -> {raw_text, corrected_text, confidence, was_corrected,
    //     correction_source, bbox}
  }

  Future<Map<String, dynamic>> structurePage({
    required int pageNumber,
    required List<Map<String, dynamic>> elements, // from recognizeLine, + type/bbox
    required String personality, // clean_notes | study_guide | lecture_report |
                                  // research_document | meeting_notes | flashcards
    String? instructions,
  }) async {
    final resp = await http.post(
      Uri.parse('$baseUrl/structure'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({
        'page': {'page': pageNumber, 'elements': elements},
        'personality': personality,
        'instructions': instructions,
      }),
    );
    if (resp.statusCode != 200) {
      throw Exception('structure failed: ${resp.statusCode} ${resp.body}');
    }
    return jsonDecode(resp.body) as Map<String, dynamic>; // -> {markdown, personality}
  }

  /// Returns the decoded file bytes and a suggested filename.
  Future<(String filename, Uint8List bytes)> generateDocument({
    required String markdown,
    required String title,
    String outputFormat = 'docx', // 'docx' | 'md'
  }) async {
    final resp = await http.post(
      Uri.parse('$baseUrl/generate'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({
        'markdown': markdown,
        'title': title,
        'output_format': outputFormat,
      }),
    );
    if (resp.statusCode != 200) {
      throw Exception('generate failed: ${resp.statusCode} ${resp.body}');
    }
    final body = jsonDecode(resp.body) as Map<String, dynamic>;
    final bytes = base64Decode(body['content_base64'] as String);
    return (body['filename'] as String, bytes);
  }
}

// Example element shape to pass into structurePage() -- build this list from
// the responses you accumulated via recognizeLine() as the user writes:
//
// {
//   "type": "unknown",            // classifier fills this in server-side
//   "raw_text": el['raw_text'],
//   "corrected_text": el['corrected_text'],
//   "confidence": el['confidence'],
//   "bbox": el['bbox'],
// }
