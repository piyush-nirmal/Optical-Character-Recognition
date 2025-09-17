from PIL import Image, ImageDraw, ImageFont


def main() -> None:
	img = Image.new("RGB", (600, 160), "white")
	draw = ImageDraw.Draw(img)
	text = "Hello OCR 123"
	try:
		font = ImageFont.truetype("arial.ttf", 48)
	except Exception:
		font = ImageFont.load_default()
	draw.text((20, 40), text, fill="black", font=font)
	img.save("test_ocr.png")
	print("created test_ocr.png")


if __name__ == "__main__":
	main()


