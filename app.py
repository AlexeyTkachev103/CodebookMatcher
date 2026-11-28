from classificator_app.web import create_app

app = create_app()

if __name__ == "__main__":
    import os
    host = os.environ.get("WEBAPP_HOST", "127.0.0.1")
    port = int(os.environ.get("WEBAPP_PORT", "5051"))
    app.run(host=host, port=port)
