#!/bin/bash
# convert_to_gguf.sh — Convert fine-tuned model to GGUF

FINAL_MODEL="./output/final_model"
OUTPUT_NAME="automotive_mistral_7b"

echo "═══════════════════════════════════════"
echo "  CONVERT TO GGUF FOR JETSON DEPLOYMENT"
echo "═══════════════════════════════════════"

# Step 1: Convert to F16 GGUF
echo ""
echo "[1/3] Converting to F16 GGUF..."
python3 llama.cpp/convert.py \
    "$FINAL_MODEL" \
    --outtype f16 \
    --outfile "${OUTPUT_NAME}_f16.gguf"
echo "   ✅ F16 GGUF created"

# Step 2: Quantize to Q4_K_M
echo ""
echo "[2/3] Quantizing to Q4_K_M..."
./llama.cpp/build/bin/llama-quantize \
    "${OUTPUT_NAME}_f16.gguf" \
    "${OUTPUT_NAME}_Q4_K_M.gguf" \
    Q4_K_M
echo "   ✅ Q4_K_M quantization done"

# Step 3: Also create Q5_K_M for higher quality
echo ""
echo "[3/3] Creating Q5_K_M variant..."
./llama.cpp/build/bin/llama-quantize \
    "${OUTPUT_NAME}_f16.gguf" \
    "${OUTPUT_NAME}_Q5_K_M.gguf" \
    Q5_K_M

echo ""
echo "═══════════════════════════════════════"
echo "  FILES CREATED:"
ls -lh ${OUTPUT_NAME}*.gguf
echo ""
echo "  COPY TO JETSON:"
echo "  scp ${OUTPUT_NAME}_Q4_K_M.gguf nvidia@jetson:/nvme/models/"
echo "═══════════════════════════════════════"
