package com.qemudroid.gpudebug;

import android.app.Activity;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.LinearGradient;
import android.graphics.Paint;
import android.graphics.Shader;
import android.opengl.GLES30;
import android.opengl.GLSurfaceView;
import android.opengl.GLUtils;
import android.os.Bundle;
import android.util.Log;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.Locale;

import javax.microedition.khronos.egl.EGLConfig;
import javax.microedition.khronos.opengles.GL10;

public class MainActivity extends Activity {
    private static final String TAG = "GpuDebug";

    private static final String[] SCENE_NAMES = {
        "0: TRI", "1: TEX", "2: FETCH", "3: WALL",
        "4: BLEND", "5: FBO", "6: INST", "7: AUDIT"
    };

    private GLSurfaceView glView;
    private DebugRenderer renderer;
    private TextView headerText;
    private TextView auditText;
    private Button[] sceneButtons;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(0xFF10141C);

        headerText = new TextView(this);
        headerText.setTextColor(0xFFE6EDF3);
        headerText.setBackgroundColor(0xFF161B22);
        headerText.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        headerText.setPadding(18, 28, 18, 12);
        headerText.setText("Mali-G52 Bifrost v7 GPU Debug — initializing GLES 3.0...");
        root.addView(headerText, new LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT));

        auditText = new TextView(this);
        auditText.setTextColor(0xFF7EE787);
        auditText.setBackgroundColor(0xFF0D1117);
        auditText.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        auditText.setPadding(18, 8, 18, 8);
        auditText.setText("Tap any scene or 7: AUDIT for glReadPixels verification.");
        root.addView(auditText, new LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT));

        glView = new GLSurfaceView(this);
        glView.setEGLContextClientVersion(3);
        glView.setEGLConfigChooser(8, 8, 8, 8, 16, 0);
        renderer = new DebugRenderer();
        glView.setRenderer(renderer);
        glView.setRenderMode(GLSurfaceView.RENDERMODE_CONTINUOUSLY);
        root.addView(glView, new LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, 0, 1.0f));

        sceneButtons = new Button[SCENE_NAMES.length];
        for (int row = 0; row < 2; row++) {
            LinearLayout bar = new LinearLayout(this);
            bar.setOrientation(LinearLayout.HORIZONTAL);
            bar.setBackgroundColor(0xFF161B22);
            bar.setPadding(6, 4, 6, 4);
            for (int col = 0; col < 4; col++) {
                final int idx = row * 4 + col;
                Button b = new Button(this);
                b.setText(SCENE_NAMES[idx]);
                b.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
                b.setAllCaps(false);
                b.setPadding(4, 10, 4, 10);
                b.setOnClickListener(new View.OnClickListener() {
                    @Override
                    public void onClick(View v) {
                        selectScene(idx);
                    }
                });
                LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                    0, LinearLayout.LayoutParams.WRAP_CONTENT, 1.0f);
                lp.setMargins(4, 4, 4, 4);
                bar.addView(b, lp);
                sceneButtons[idx] = b;
            }
            root.addView(bar, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT));
        }

        setContentView(root);
        selectScene(7); /* Launch directly into AUTO_AUDIT so first screen shows full report! */
    }

    private void selectScene(int idx) {
        renderer.setScene(idx);
        for (int i = 0; i < sceneButtons.length; i++) {
            sceneButtons[i].setBackgroundColor(i == idx ? 0xFF1F6FEB : 0xFF30363D);
            sceneButtons[i].setTextColor(0xFFFFFFFF);
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (glView != null) glView.onResume();
    }

    @Override
    protected void onPause() {
        super.onPause();
        if (glView != null) glView.onPause();
    }

    private void updateUi(final String header, final String audit) {
        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                if (header != null) headerText.setText(header);
                if (audit != null) auditText.setText(audit);
            }
        });
    }

    /* =====================================================================
     * GLES 3.0 Renderer with 7 targeted Bifrost v7 test scenes + AUTO_AUDIT
     * ===================================================================== */
    private class DebugRenderer implements GLSurfaceView.Renderer {
        private volatile int currentScene = 7;
        private volatile boolean auditDirty = true;

        private int width = 720, height = 1000;
        private String gpuInfo = "";
        private long frameCount = 0;
        private long lastFpsMs = 0;
        private float currentFps = 0f;

        private int progColor, progTex, progFetch, progWall, progInst, progSolid;
        private int texChecker, texNpot, texWall;
        private int fboId, fboTex;
        private FloatBuffer triBuf, quadBuf, quadUvBuf;
        private final ByteBuffer readBuf = ByteBuffer.allocateDirect(4).order(ByteOrder.nativeOrder());
        private String lastAuditSummary = "Running audit...";
        private final boolean[] auditPass = new boolean[7];

        public void setScene(int s) {
            currentScene = s;
            if (s == 7) auditDirty = true;
        }

        @Override
        public void onSurfaceCreated(GL10 gl, EGLConfig config) {
            String rendererStr = GLES30.glGetString(GLES30.GL_RENDERER);
            String versionStr = GLES30.glGetString(GLES30.GL_VERSION);
            gpuInfo = rendererStr + " | " + versionStr;
            Log.i(TAG, "GL_INIT: " + gpuInfo);

            initGeometry();
            initShaders();
            initTextures();
            initFbo();
            auditDirty = true;
            lastFpsMs = System.currentTimeMillis();
        }

        @Override
        public void onSurfaceChanged(GL10 gl, int w, int h) {
            width = Math.max(1, w);
            height = Math.max(1, h);
            GLES30.glViewport(0, 0, width, height);
            auditDirty = true;
            Log.i(TAG, "SURFACE_CHANGED: " + width + "x" + height);
        }

        @Override
        public void onDrawFrame(GL10 gl) {
            frameCount++;
            long now = System.currentTimeMillis();
            if (now - lastFpsMs >= 1000) {
                currentFps = (frameCount * 1000f) / (float) Math.max(1, now - lastFpsMs);
                frameCount = 0;
                lastFpsMs = now;
                updateUi(String.format(Locale.US, "%s | Scene %s | %.1f FPS",
                    gpuInfo, SCENE_NAMES[currentScene], currentFps), null);
            }

            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);
            GLES30.glViewport(0, 0, width, height);
            GLES30.glDisable(GLES30.GL_SCISSOR_TEST);
            GLES30.glDisable(GLES30.GL_DEPTH_TEST);
            GLES30.glDisable(GLES30.GL_BLEND);

            if (currentScene == 7) {
                if (auditDirty) {
                    runFullAudit();
                    auditDirty = false;
                }
                drawAuditScoreboard();
            } else {
                drawScene(currentScene);
                if (frameCount == 1) {
                    int px = readPixel(width / 2, height / 2);
                    String msg = String.format(Locale.US, "Scene %s center(%d,%d) = #%08X",
                        SCENE_NAMES[currentScene], width / 2, height / 2, px);
                    Log.i(TAG, msg);
                    updateUi(null, msg);
                }
            }
        }

        private void drawScene(int s) {
            switch (s) {
                case 0: drawSceneTri(); break;
                case 1: drawSceneTex(texChecker, progTex); break;
                case 2: drawSceneTex(texNpot, progFetch); break;
                case 3: drawSceneWallpaper(); break;
                case 4: drawSceneBlend(); break;
                case 5: drawSceneFbo(); break;
                case 6: drawSceneInstanced(); break;
            }
        }

        /* Scene 0: Solid clear (dark navy) + RGB gradient triangle */
        private void drawSceneTri() {
            GLES30.glClearColor(0.08f, 0.12f, 0.25f, 1.0f);
            GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT);
            GLES30.glUseProgram(progColor);
            triBuf.position(0);
            GLES30.glEnableVertexAttribArray(0);
            GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 20, triBuf);
            triBuf.position(2);
            GLES30.glEnableVertexAttribArray(1);
            GLES30.glVertexAttribPointer(1, 3, GLES30.GL_FLOAT, false, 20, triBuf);
            GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3);
            GLES30.glDisableVertexAttribArray(0);
            GLES30.glDisableVertexAttribArray(1);
        }

        /* Scene 1 (texture) & Scene 2 (texelFetch) */
        private void drawSceneTex(int tex, int prog) {
            GLES30.glClearColor(0.1f, 0.1f, 0.1f, 1.0f);
            GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT);
            GLES30.glUseProgram(prog);
            GLES30.glActiveTexture(GLES30.GL_TEXTURE0);
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, tex);
            GLES30.glUniform1i(GLES30.glGetUniformLocation(prog, "uTex"), 0);
            drawQuad();
        }

        /* Scene 3: Exact Android ImageWallpaper style fullscreen 1080x1920 Bitmap texture */
        private void drawSceneWallpaper() {
            GLES30.glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
            GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT);
            GLES30.glEnable(GLES30.GL_BLEND);
            GLES30.glBlendFunc(GLES30.GL_ONE, GLES30.GL_ONE_MINUS_SRC_ALPHA);
            GLES30.glEnable(GLES30.GL_DITHER);
            GLES30.glUseProgram(progWall);
            GLES30.glActiveTexture(GLES30.GL_TEXTURE0);
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texWall);
            GLES30.glUniform1i(GLES30.glGetUniformLocation(progWall, "uTex"), 0);
            GLES30.glUniform1f(GLES30.glGetUniformLocation(progWall, "uAlpha"), 1.0f);
            drawQuad();
            GLES30.glDisable(GLES30.GL_BLEND);
        }

        /* Scene 4: Alpha blending modes (SRC_ALPHA, premultiplied, additive, constant) */
        private void drawSceneBlend() {
            GLES30.glClearColor(0.15f, 0.15f, 0.20f, 1.0f);
            GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT);
            GLES30.glUseProgram(progSolid);
            /* Base opaque red square on left */
            GLES30.glDisable(GLES30.GL_BLEND);
            drawRect(-0.75f, -0.5f, 0.25f, 0.5f, 0.90f, 0.15f, 0.15f, 1.0f);
            /* Overlapping 50% SRC_ALPHA green square (center = olive yellow!) */
            GLES30.glEnable(GLES30.GL_BLEND);
            GLES30.glBlendFunc(GLES30.GL_SRC_ALPHA, GLES30.GL_ONE_MINUS_SRC_ALPHA);
            drawRect(-0.25f, -0.5f, 0.75f, 0.5f, 0.10f, 0.90f, 0.15f, 0.5f);
            /* Top bar: additive blue + red = magenta */
            GLES30.glBlendFunc(GLES30.GL_ONE, GLES30.GL_ONE);
            drawRect(-0.75f, 0.55f, 0.75f, 0.85f, 0.20f, 0.10f, 0.80f, 1.0f);
            /* Bottom bar: constant blend color */
            GLES30.glBlendColor(0.25f, 0.75f, 0.90f, 1.0f);
            GLES30.glBlendFunc(GLES30.GL_CONSTANT_COLOR, GLES30.GL_ZERO);
            drawRect(-0.75f, -0.85f, 0.75f, -0.55f, 1.0f, 1.0f, 1.0f, 1.0f);
            GLES30.glDisable(GLES30.GL_BLEND);
        }

        /* Scene 5: Offscreen FBO + glScissor + sample FBO texture back onto main screen */
        private void drawSceneFbo() {
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fboId);
            GLES30.glViewport(0, 0, 256, 256);
            GLES30.glDisable(GLES30.GL_SCISSOR_TEST);
            GLES30.glClearColor(0.05f, 0.20f, 0.85f, 1.0f);
            GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT);
            GLES30.glEnable(GLES30.GL_SCISSOR_TEST);
            GLES30.glScissor(64, 64, 128, 128);
            GLES30.glClearColor(0.95f, 0.75f, 0.05f, 1.0f);
            GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT);
            GLES30.glDisable(GLES30.GL_SCISSOR_TEST);

            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);
            GLES30.glViewport(0, 0, width, height);
            drawSceneTex(fboTex, progTex);
        }

        /* Scene 6: 16 instanced quads (gl_InstanceID) + discard (+ATEST) circle cutout */
        private void drawSceneInstanced() {
            GLES30.glClearColor(0.08f, 0.08f, 0.12f, 1.0f);
            GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT);
            GLES30.glUseProgram(progInst);
            quadBuf.position(0);
            GLES30.glEnableVertexAttribArray(0);
            GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 0, quadBuf);
            GLES30.glDrawArraysInstanced(GLES30.GL_TRIANGLE_STRIP, 0, 4, 16);
            GLES30.glDisableVertexAttribArray(0);
        }

        private void runFullAudit() {
            StringBuilder sb = new StringBuilder();
            int passed = 0;

            /* 0: TRI — center should be interpolated RGB (~85,85,85), corner clear navy */
            drawSceneTri();
            int c0 = readPixel(width / 2, height / 2);
            int bg0 = readPixel(8, 8);
            boolean p0 = (red(c0) > 40 && green(c0) > 40 && blue(c0) > 40) && (blue(bg0) > red(bg0) + 15);
            auditPass[0] = p0;
            sb.append(fmtAudit("0:TRI", p0, c0, bg0));

            /* 1: TEX — center should be non-black textured pixel */
            drawSceneTex(texChecker, progTex);
            int c1 = readPixel(width / 2, height / 2);
            int q1 = readPixel(width / 4, height / 4);
            boolean p1 = (c1 != q1) && ((red(c1) + green(c1) + blue(c1)) > 80 || (red(q1) + green(q1) + blue(q1)) > 80);
            auditPass[1] = p1;
            sb.append(fmtAudit("1:TEX", p1, c1, q1));

            /* 2: FETCH — texelFetch NPOT 197x131 gradient */
            drawSceneTex(texNpot, progFetch);
            int c2 = readPixel(width / 2, height / 2);
            int r2 = readPixel(width * 3 / 4, height * 3 / 4);
            boolean p2 = (red(r2) > red(c2) + 20) || (green(r2) > green(c2) + 20);
            auditPass[2] = p2;
            sb.append(fmtAudit("2:FETCH", p2, c2, r2));

            /* 3: WALL — 1080x1920 ImageWallpaper Bitmap + GL_BLEND(ONE, 1-SRC_ALPHA) */
            drawSceneWallpaper();
            int c3 = readPixel(width / 2, height / 2);
            int top3 = readPixel(width / 2, height * 3 / 4);
            boolean p3 = (red(c3) + green(c3) + blue(c3)) > 120 && (c3 != 0xFF000000);
            auditPass[3] = p3;
            sb.append(fmtAudit("3:WALL", p3, c3, top3));

            /* 4: BLEND — center overlap of 50% green over red => R~125, G~133 */
            drawSceneBlend();
            int c4 = readPixel(width / 2, height / 2);
            int bot4 = readPixel(width / 2, height / 8);
            boolean p4 = (red(c4) > 70 && green(c4) > 70) && (blue(bot4) > 150);
            auditPass[4] = p4;
            sb.append(fmtAudit("4:BLEND", p4, c4, bot4));

            /* 5: FBO+SCISSOR — center yellow (R>180, G>140, B<80), edge blue (B>150) */
            drawSceneFbo();
            int c5 = readPixel(width / 2, height / 2);
            int edge5 = readPixel(width / 10, height / 10);
            boolean p5 = (red(c5) > 180 && green(c5) > 140 && blue(c5) < 80) && (blue(edge5) > 150);
            auditPass[5] = p5;
            sb.append(fmtAudit("5:FBO", p5, c5, edge5));

            /* 6: INST+ATEST — center of cell (1,1) should be discarded (bg), ring bright */
            drawSceneInstanced();
            int bg6 = readPixel(width * 3 / 8, height * 3 / 8);
            int ring6 = readPixel(width * 3 / 8 + width / 12, height * 3 / 8);
            boolean p6 = (red(bg6) < 40 && green(bg6) < 40) && ((red(ring6) + green(ring6) + blue(ring6)) > 150);
            auditPass[6] = p6;
            sb.append(fmtAudit("6:INST", p6, bg6, ring6));

            for (boolean b : auditPass) if (b) passed++;
            lastAuditSummary = String.format(Locale.US, "AUDIT %d/7 PASS | %s", passed, sb.toString().trim());
            Log.i(TAG, lastAuditSummary);
            updateUi(String.format(Locale.US, "%s | AUTO_AUDIT %d/7 PASS", gpuInfo, passed), lastAuditSummary);
        }

        private void drawAuditScoreboard() {
            GLES30.glClearColor(0.06f, 0.08f, 0.12f, 1.0f);
            GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT);
            GLES30.glUseProgram(progSolid);
            for (int i = 0; i < 7; i++) {
                float y1 = 0.85f - i * 0.24f;
                float y0 = y1 - 0.18f;
                if (auditPass[i]) {
                    drawRect(-0.85f, y0, 0.85f, y1, 0.12f, 0.72f, 0.30f, 1.0f);
                } else {
                    drawRect(-0.85f, y0, 0.85f, y1, 0.85f, 0.18f, 0.18f, 1.0f);
                }
            }
        }

        private String fmtAudit(String name, boolean ok, int pA, int pB) {
            return String.format(Locale.US, "%s:%s(%06X/%06X) ",
                name, ok ? "OK" : "FAIL", pA & 0xFFFFFF, pB & 0xFFFFFF);
        }

        private int readPixel(int x, int y) {
            GLES30.glFinish();
            readBuf.position(0);
            GLES30.glReadPixels(x, y, 1, 1, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, readBuf);
            int r = readBuf.get(0) & 0xFF;
            int g = readBuf.get(1) & 0xFF;
            int b = readBuf.get(2) & 0xFF;
            int a = readBuf.get(3) & 0xFF;
            return (a << 24) | (r << 16) | (g << 8) | b;
        }

        private int red(int c) { return (c >> 16) & 0xFF; }
        private int green(int c) { return (c >> 8) & 0xFF; }
        private int blue(int c) { return c & 0xFF; }

        private void drawQuad() {
            quadUvBuf.position(0);
            GLES30.glEnableVertexAttribArray(0);
            GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 16, quadUvBuf);
            quadUvBuf.position(2);
            GLES30.glEnableVertexAttribArray(1);
            GLES30.glVertexAttribPointer(1, 2, GLES30.GL_FLOAT, false, 16, quadUvBuf);
            GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4);
            GLES30.glDisableVertexAttribArray(0);
            GLES30.glDisableVertexAttribArray(1);
        }

        private void drawRect(float x0, float y0, float x1, float y1, float r, float g, float b, float a) {
            float[] v = { x0, y0, x1, y0, x0, y1, x1, y1 };
            FloatBuffer fb = makeFloatBuf(v);
            GLES30.glUniform4f(GLES30.glGetUniformLocation(progSolid, "uColor"), r, g, b, a);
            GLES30.glEnableVertexAttribArray(0);
            GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 0, fb);
            GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4);
            GLES30.glDisableVertexAttribArray(0);
        }

        private void initGeometry() {
            triBuf = makeFloatBuf(new float[] {
                 0.0f,  0.75f,  1.0f, 0.1f, 0.1f,
                -0.8f, -0.65f,  0.1f, 1.0f, 0.1f,
                 0.8f, -0.65f,  0.1f, 0.2f, 1.0f
            });
            quadBuf = makeFloatBuf(new float[] {
                -1f, -1f,  1f, -1f,  -1f, 1f,  1f, 1f
            });
            quadUvBuf = makeFloatBuf(new float[] {
                -1f, -1f, 0f, 1f,
                 1f, -1f, 1f, 1f,
                -1f,  1f, 0f, 0f,
                 1f,  1f, 1f, 0f
            });
        }

        private void initShaders() {
            progColor = linkProgram(
                "#version 300 es\n" +
                "layout(location=0) in vec2 aPos;\n" +
                "layout(location=1) in vec3 aCol;\n" +
                "out vec3 vCol;\n" +
                "void main() { vCol = aCol; gl_Position = vec4(aPos, 0.0, 1.0); }\n",
                "#version 300 es\n" +
                "precision mediump float;\n" +
                "in vec3 vCol;\n" +
                "out vec4 oCol;\n" +
                "void main() { oCol = vec4(vCol, 1.0); }\n");

            progSolid = linkProgram(
                "#version 300 es\n" +
                "layout(location=0) in vec2 aPos;\n" +
                "void main() { gl_Position = vec4(aPos, 0.0, 1.0); }\n",
                "#version 300 es\n" +
                "precision mediump float;\n" +
                "uniform vec4 uColor;\n" +
                "out vec4 oCol;\n" +
                "void main() { oCol = uColor; }\n");

            String texVs =
                "#version 300 es\n" +
                "layout(location=0) in vec2 aPos;\n" +
                "layout(location=1) in vec2 aUv;\n" +
                "out vec2 vUv;\n" +
                "void main() { vUv = aUv; gl_Position = vec4(aPos, 0.0, 1.0); }\n";

            progTex = linkProgram(texVs,
                "#version 300 es\n" +
                "precision mediump float;\n" +
                "uniform sampler2D uTex;\n" +
                "in vec2 vUv;\n" +
                "out vec4 oCol;\n" +
                "void main() { oCol = texture(uTex, vUv); }\n");

            progFetch = linkProgram(texVs,
                "#version 300 es\n" +
                "precision mediump float;\n" +
                "uniform sampler2D uTex;\n" +
                "in vec2 vUv;\n" +
                "out vec4 oCol;\n" +
                "void main() {\n" +
                "  ivec2 sz = textureSize(uTex, 0);\n" +
                "  ivec2 p = clamp(ivec2(vUv * vec2(sz)), ivec2(0), sz - 1);\n" +
                "  oCol = texelFetch(uTex, p, 0);\n" +
                "}\n");

            progWall = linkProgram(texVs,
                "#version 300 es\n" +
                "precision mediump float;\n" +
                "uniform sampler2D uTex;\n" +
                "uniform float uAlpha;\n" +
                "in vec2 vUv;\n" +
                "out vec4 oCol;\n" +
                "void main() {\n" +
                "  vec4 c = texture(uTex, vUv);\n" +
                "  oCol = vec4(c.rgb * uAlpha, c.a * uAlpha);\n" +
                "}\n");

            progInst = linkProgram(
                "#version 300 es\n" +
                "layout(location=0) in vec2 aPos;\n" +
                "out vec2 vLocal;\n" +
                "out vec3 vCol;\n" +
                "void main() {\n" +
                "  int id = gl_InstanceID;\n" +
                "  int cx = id % 4;\n" +
                "  int cy = id / 4;\n" +
                "  vec2 center = vec2(-0.75 + float(cx) * 0.5, -0.75 + float(cy) * 0.5);\n" +
                "  vLocal = aPos;\n" +
                "  vCol = vec3(0.3 + 0.2 * float(cx), 0.3 + 0.2 * float(cy), 0.9 - 0.15 * float(cx));\n" +
                "  gl_Position = vec4(center + aPos * 0.20, 0.0, 1.0);\n" +
                "}\n",
                "#version 300 es\n" +
                "precision mediump float;\n" +
                "in vec2 vLocal;\n" +
                "in vec3 vCol;\n" +
                "out vec4 oCol;\n" +
                "void main() {\n" +
                "  float d = length(vLocal);\n" +
                "  if (d < 0.42 || d > 0.92) discard;\n" +
                "  oCol = vec4(vCol, 1.0);\n" +
                "}\n");
        }

        private void initTextures() {
            /* 1. 256x256 RGBA8 checkerboard + color ramp */
            ByteBuffer bb = ByteBuffer.allocateDirect(256 * 256 * 4);
            for (int y = 0; y < 256; y++) {
                for (int x = 0; x < 256; x++) {
                    boolean chk = (((x >> 5) ^ (y >> 5)) & 1) == 0;
                    bb.put((byte) (chk ? x : 255 - x));
                    bb.put((byte) (chk ? y : 64));
                    bb.put((byte) (chk ? 220 : 40));
                    bb.put((byte) 255);
                }
            }
            bb.position(0);
            texChecker = createTexture(256, 256, bb, GLES30.GL_LINEAR);

            /* 2. NPOT 197x131 gradient for texelFetch */
            ByteBuffer nb = ByteBuffer.allocateDirect(197 * 131 * 4);
            for (int y = 0; y < 131; y++) {
                for (int x = 0; x < 197; x++) {
                    nb.put((byte) ((x * 255) / 196));
                    nb.put((byte) ((y * 255) / 130));
                    nb.put((byte) 180);
                    nb.put((byte) 255);
                }
            }
            nb.position(0);
            texNpot = createTexture(197, 131, nb, GLES30.GL_NEAREST);

            /* 3. High-res 1080x1920 Bitmap uploaded via GLUtils.texImage2D (ImageWallpaper path!) */
            Bitmap bmp = Bitmap.createBitmap(1080, 1920, Bitmap.Config.ARGB_8888);
            Canvas cv = new Canvas(bmp);
            Paint p = new Paint();
            p.setShader(new LinearGradient(0, 0, 1080, 1920,
                new int[] { 0xFF7B2FF7, 0xFF2196F3, 0xFFF7971E },
                null, Shader.TileMode.CLAMP));
            cv.drawRect(0, 0, 1080, 1920, p);
            p.setShader(null);
            p.setColor(0xCCFFFFFF);
            p.setStrokeWidth(6f);
            for (int x = 0; x <= 1080; x += 180) cv.drawLine(x, 0, x, 1920, p);
            for (int y = 0; y <= 1920; y += 240) cv.drawLine(0, y, 1080, y, p);
            int[] ids = new int[1];
            GLES30.glGenTextures(1, ids, 0);
            texWall = ids[0];
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texWall);
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR);
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR);
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE);
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE);
            GLUtils.texImage2D(GLES30.GL_TEXTURE_2D, 0, bmp, 0);
            bmp.recycle();
        }

        private void initFbo() {
            int[] t = new int[1], f = new int[1];
            GLES30.glGenTextures(1, t, 0);
            fboTex = t[0];
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fboTex);
            GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA8, 256, 256, 0,
                GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, null);
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_NEAREST);
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_NEAREST);

            GLES30.glGenFramebuffers(1, f, 0);
            fboId = f[0];
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fboId);
            GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0,
                GLES30.GL_TEXTURE_2D, fboTex, 0);
            int st = GLES30.glCheckFramebufferStatus(GLES30.GL_FRAMEBUFFER);
            Log.i(TAG, "FBO_STATUS: 0x" + Integer.toHexString(st));
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);
        }

        private int createTexture(int w, int h, ByteBuffer data, int filter) {
            int[] ids = new int[1];
            GLES30.glGenTextures(1, ids, 0);
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, ids[0]);
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, filter);
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, filter);
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE);
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE);
            GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA8, w, h, 0,
                GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, data);
            return ids[0];
        }

        private int compileShader(int type, String src) {
            int s = GLES30.glCreateShader(type);
            GLES30.glShaderSource(s, src);
            GLES30.glCompileShader(s);
            int[] ok = new int[1];
            GLES30.glGetShaderiv(s, GLES30.GL_COMPILE_STATUS, ok, 0);
            if (ok[0] == 0) {
                Log.e(TAG, "SHADER_ERR: " + GLES30.glGetShaderInfoLog(s));
            }
            return s;
        }

        private int linkProgram(String vs, String fs) {
            int v = compileShader(GLES30.GL_VERTEX_SHADER, vs);
            int f = compileShader(GLES30.GL_FRAGMENT_SHADER, fs);
            int p = GLES30.glCreateProgram();
            GLES30.glAttachShader(p, v);
            GLES30.glAttachShader(p, f);
            GLES30.glLinkProgram(p);
            int[] ok = new int[1];
            GLES30.glGetProgramiv(p, GLES30.GL_LINK_STATUS, ok, 0);
            if (ok[0] == 0) {
                Log.e(TAG, "LINK_ERR: " + GLES30.glGetProgramInfoLog(p));
            }
            return p;
        }

        private FloatBuffer makeFloatBuf(float[] arr) {
            FloatBuffer fb = ByteBuffer.allocateDirect(arr.length * 4)
                .order(ByteOrder.nativeOrder()).asFloatBuffer();
            fb.put(arr).position(0);
            return fb;
        }
    }
}
