from app.infer import get_detector

if __name__ == "__main__":
    print("Loading model...")
    det = get_detector()
    print("OK! num classes =", len(det.names))
