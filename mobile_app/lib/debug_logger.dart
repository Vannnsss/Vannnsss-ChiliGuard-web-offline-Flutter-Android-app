import 'dart:io';

class DebugLogger {
  static final List<String> _entries = [];
  static String? previousSessionLog;

  static File get _logFile =>
      File('${Directory.systemTemp.path}${Platform.pathSeparator}chiliguard_debug.log');

  static String get logFilePath => _logFile.path;

  static void initAndLoadPrevious() {
    try {
      if (_logFile.existsSync()) {
        final content = _logFile.readAsStringSync().trim();
        if (content.isNotEmpty) {
          previousSessionLog = content;
        }
      }
      _logFile.writeAsStringSync('', flush: true);
    } catch (_) {
      // Abaikan jika filesystem tidak tersedia (mis. widget test)
    }
  }

  static void log(String message) {
    final now = DateTime.now().toIso8601String().substring(11, 23);
    final line = '[$now] $message';
    _entries.add(line);
    try {
      _logFile.writeAsStringSync('$line\n', mode: FileMode.append, flush: true);
    } catch (_) {
      // Abaikan pada environment test
    }
  }

  static List<String> get entries => List.unmodifiable(_entries);

  static String dumpAll() {
    final buf = StringBuffer();
    if (previousSessionLog != null && previousSessionLog!.isNotEmpty) {
      buf.writeln('=== LOG SESI SEBELUMNYA ===');
      buf.writeln(previousSessionLog);
      buf.writeln('');
    }
    buf.writeln('=== LOG SESI SAAT INI ===');
    buf.writeln(_entries.isEmpty ? '(belum ada log)' : _entries.join('\n'));
    return buf.toString();
  }

  static void clear() {
    _entries.clear();
    previousSessionLog = null;
    try {
      if (_logFile.existsSync()) _logFile.writeAsStringSync('', flush: true);
    } catch (_) {}
  }
}
