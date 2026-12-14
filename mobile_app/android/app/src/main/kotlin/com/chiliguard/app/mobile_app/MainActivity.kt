package com.chiliguard.app.mobile_app

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import io.flutter.FlutterInjector
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import java.nio.FloatBuffer
import java.util.concurrent.Executors

class MainActivity : FlutterActivity() {
    private val channelName = "com.chiliguard.app/yolo"
    private val executor = Executors.newSingleThreadExecutor()

    @Volatile
    private var ortEnv: OrtEnvironment? = null

    @Volatile
    private var ortSession: OrtSession? = null

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)

        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, channelName)
            .setMethodCallHandler { call, result ->
                when (call.method) {
                    "init" -> executor.execute {
                        try {
                            if (ortSession == null) {
                                val env = OrtEnvironment.getEnvironment()
                                ortEnv = env
                                val assetKey = FlutterInjector.instance()
                                    .flutterLoader()
                                    .getLookupKeyForAsset("assets/models/best.onnx")
                                val modelBytes = assets.open(assetKey).use { it.readBytes() }
                                val opts = OrtSession.SessionOptions().apply {
                                    setIntraOpNumThreads(2)
                                    setInterOpNumThreads(1)
                                }
                                ortSession = env.createSession(modelBytes, opts)
                            }
                            val s = ortSession!!
                            val info = mapOf(
                                "inputs" to s.inputNames.toList(),
                                "outputs" to s.outputNames.toList()
                            )
                            runOnUiThread { result.success(info) }
                        } catch (e: Throwable) {
                            runOnUiThread {
                                result.error("INIT_ERROR", e.message, e.stackTraceToString())
                            }
                        }
                    }

                    "run" -> {
                        val input = call.argument<FloatArray>("input")
                        val shape = call.argument<List<Int>>("shape")
                        if (input == null || shape == null) {
                            result.error("INVALID_ARG", "Missing input or shape", null)
                            return@setMethodCallHandler
                        }
                        executor.execute {
                            var inputTensor: OnnxTensor? = null
                            var outputs: OrtSession.Result? = null
                            try {
                                val env = ortEnv ?: throw IllegalStateException("Env not initialized")
                                val session = ortSession ?: throw IllegalStateException("Session not initialized")
                                val longShape = shape.map { it.toLong() }.toLongArray()
                                inputTensor = OnnxTensor.createTensor(
                                    env,
                                    FloatBuffer.wrap(input),
                                    longShape
                                )
                                val inputName = session.inputNames.first()
                                outputs = session.run(mapOf(inputName to inputTensor))
                                val outTensor = outputs.get(0) as OnnxTensor
                                val buf = outTensor.floatBuffer
                                val outArray = FloatArray(buf.remaining())
                                buf.get(outArray)
                                runOnUiThread { result.success(outArray) }
                            } catch (e: Throwable) {
                                runOnUiThread {
                                    result.error("RUN_ERROR", e.message, e.stackTraceToString())
                                }
                            } finally {
                                outputs?.close()
                                inputTensor?.close()
                            }
                        }
                    }

                    "dispose" -> {
                        executor.execute {
                            try {
                                ortSession?.close()
                                ortSession = null
                                runOnUiThread { result.success(null) }
                            } catch (e: Throwable) {
                                runOnUiThread { result.error("DISPOSE_ERROR", e.message, null) }
                            }
                        }
                    }

                    else -> result.notImplemented()
                }
            }
    }

    override fun onDestroy() {
        executor.shutdown()
        ortSession?.close()
        ortSession = null
        super.onDestroy()
    }
}
