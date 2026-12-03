import { ImageResponse } from "next/og";

export const size = { width: 1200, height: 630 };
export const contentType = "image/png";

export default function OpenGraphImage() {
  return new ImageResponse(
    (
      <div
        style={{
          width: "100%",
          height: "100%",
          display: "flex",
          flexDirection: "column",
          justifyContent: "space-between",
          padding: "72px",
          background:
            "radial-gradient(circle at 78% 8%, #b9f5d8 0%, transparent 34%), radial-gradient(circle at 8% 92%, #c9f0ff 0%, transparent 32%), #f6fbf7",
          color: "#102a21",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 18 }}>
          <div
            style={{
              width: 54,
              height: 54,
              borderRadius: 16,
              background: "linear-gradient(135deg, #0f9d76, #0ea5a5)",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              color: "white",
              fontSize: 30,
              fontWeight: 700,
            }}
          >
            ♻
          </div>
          <div style={{ display: "flex", flexDirection: "column" }}>
            <div style={{ fontSize: 28, fontWeight: 700, letterSpacing: -0.5 }}>
              EcoLens
            </div>
            <div
              style={{
                fontSize: 12,
                letterSpacing: 4,
                textTransform: "uppercase",
                color: "#557a6c",
              }}
            >
              waste intelligence
            </div>
          </div>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: 10,
              fontSize: 18,
              color: "#0f7a5d",
              background: "rgba(15, 157, 118, 0.1)",
              border: "1px solid rgba(15, 157, 118, 0.2)",
              borderRadius: 999,
              padding: "8px 16px",
              alignSelf: "flex-start",
            }}
          >
            RealWaste · 4,752 images · 9 streams
          </div>
          <div
            style={{
              display: "flex",
              flexWrap: "wrap",
              alignItems: "baseline",
              gap: 16,
              fontSize: 78,
              fontWeight: 700,
              letterSpacing: -3,
              lineHeight: 0.98,
              maxWidth: 940,
            }}
          >
            <span>Sort waste at the</span>
            <span style={{ color: "#0f9d76", fontStyle: "italic" }}>
              speed of sight.
            </span>
          </div>
          <div style={{ fontSize: 26, color: "#4b6b5f", maxWidth: 820 }}>
            A live InceptionV3 classifier with dataset insights, a model card and
            a practical disposal guide.
          </div>
        </div>

        <div style={{ display: "flex", gap: 44, fontSize: 20, color: "#2f5145" }}>
          <div style={{ display: "flex", gap: 8 }}>
            <span style={{ color: "#0f9d76", fontWeight: 700 }}>82%</span>
            test accuracy
          </div>
          <div style={{ display: "flex", gap: 8 }}>
            <span style={{ color: "#0f9d76", fontWeight: 700 }}>0.82</span>
            macro F1
          </div>
          <div style={{ display: "flex", gap: 8 }}>
            <span style={{ color: "#0f9d76", fontWeight: 700 }}>22.3M</span>
            parameters
          </div>
          <div style={{ display: "flex", gap: 8 }}>
            <span style={{ color: "#0f9d76", fontWeight: 700 }}>~200 ms</span>
            inference
          </div>
        </div>
      </div>
    ),
    size,
  );
}
