import sys
import os
import uvicorn


def main():

    import argparse
    from nat_sfc_router.register import app
    print("[CLI] Serving FastAPI app from nat_sfc_router.register:app")

    parser = argparse.ArgumentParser(description="NVIDIA SFC Router CLI")
    
    # Create subparsers for subcommand support
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # 'serve' subcommand
    serve_parser = subparsers.add_parser('serve', help='Start the FastAPI server')
    serve_parser.add_argument('--config_file', type=str, default='config.yml', help='Path to config file')
    serve_parser.add_argument('--host', type=str, default='0.0.0.0', help='Host to bind')
    serve_parser.add_argument('--port', type=int, default=8000, help='Port to bind')
    
    # Backward compatible arguments (no subcommand)
    # These are added as top-level arguments for backward compatibility
    parser.add_argument('--config_file', type=str, default='config.yml', help='Path to config file')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Host to bind')
    parser.add_argument('--port', type=int, default=8000, help='Port to bind')
    
    args = parser.parse_args()
    
    # Validate config file exists
    config_path = args.config_file
    if config_path and not os.path.exists(config_path):
        parser.error(f"Config file not found: {config_path}")
    
    # Determine if serve subcommand was used or backward compatible mode
    # If command is 'serve' or None, we run the server
    if args.command == 'serve' or args.command is None:
        uvicorn.run(app, host=args.host, port=args.port)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
