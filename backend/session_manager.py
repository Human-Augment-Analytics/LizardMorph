import os
import shutil
import uuid
import time
import json
import logging
import threading
from datetime import datetime
from typing import Optional, Dict, List

# Configure logging
logger = logging.getLogger(__name__)


class SessionManager:
    """
    Manages user sessions by creating isolated folders for each session
    and handling cleanup of session-specific files.
    """

    def __init__(self, base_sessions_dir="sessions", runtime_root=None, production_pin_factory=None):
        """
        Initialize the session manager.

        Args:
            base_sessions_dir (str): Base directory for all session folders
            runtime_root (str): Writable data root the session sweep operates on.
                Defaults to the parent of base_sessions_dir.
        """
        self.base_sessions_dir = base_sessions_dir
        self.production_pin_factory = production_pin_factory
        if runtime_root:
            self.runtime_root = os.path.abspath(runtime_root)
        else:
            self.runtime_root = os.path.dirname(os.path.abspath(base_sessions_dir))
        self.active_sessions = {}
        self._session_lock = threading.RLock()
        self.ensure_directory_exists(self.base_sessions_dir)

    def ensure_directory_exists(self, directory):
        """Create directory if it doesn't exist."""
        if not os.path.exists(directory):
            os.makedirs(directory)
            # Set proper ownership to www-data (only if we have permission)
            try:
                import pwd
                import grp
                uid = pwd.getpwnam('www-data').pw_uid
                gid = grp.getgrnam('www-data').gr_gid
                os.chown(directory, uid, gid)
                logger.info(f"Created directory with www-data ownership: {directory}")
            except (ImportError, KeyError, OSError, PermissionError) as e:
                # If we can't change ownership, that's okay - the directory will inherit
                # the group permissions from the parent directory
                logger.info(f"Created directory (ownership unchanged): {directory}")
                logger.debug(f"Ownership change failed: {e}")

    @staticmethod
    def parse_session_folder_name(folder_name: str) -> Optional[tuple]:
        """Split ``session_<timestamp>_<session_id[:8]>`` into (timestamp, short id).

        The timestamp itself contains an underscore (``%Y%m%d_%H%M%S``), so the
        short session ID is the last segment, not the third one.
        """
        if not folder_name.startswith("session_"):
            return None

        parts = folder_name.split("_")
        if len(parts) < 3:
            return None

        return "_".join(parts[1:-1]), parts[-1]

    def session_folders(self) -> List[tuple]:
        """Every session folder as ``(timestamp, short id, name, path)``, newest first."""
        if not os.path.exists(self.base_sessions_dir):
            return []

        folders = []
        for folder_name in os.listdir(self.base_sessions_dir):
            parsed = self.parse_session_folder_name(folder_name)
            if not parsed:
                continue

            session_folder = os.path.join(self.base_sessions_dir, folder_name)
            if not os.path.isdir(session_folder):
                continue

            folders.append((parsed[0], parsed[1], folder_name, session_folder))

        folders.sort(key=lambda entry: (entry[0], entry[2]), reverse=True)
        return folders

    def find_session_folder(self, session_id_short: str) -> Optional[str]:
        """Locate the session folder matching full folder name, short ID, or UUID prefix."""
        if not session_id_short:
            return None

        # Check direct folder match
        direct_path = os.path.join(self.base_sessions_dir, session_id_short)
        if os.path.isdir(direct_path):
            return direct_path

        clean_id = session_id_short.strip()
        short_candidate = clean_id.split("_")[-1] if clean_id.startswith("session_") else clean_id[:8]

        for _, short_id, folder_name, session_folder in self.session_folders():
            if (
                folder_name == clean_id
                or short_id == short_candidate
                or short_id == clean_id[:8]
                or clean_id.startswith(short_id)
            ):
                return session_folder

        return None

    def create_session(self, session_id: str = None) -> str:
        # Flask may serve concurrent requests in one worker. Do not expose a
        # session directory before its immutable production pin is durable.
        with self._session_lock:
            return self._create_session(session_id)

    def _create_session(self, session_id: str = None) -> str:
        """
        Create a new session with a unique session ID.

        Returns:
            str: Unique session ID
        """
        if session_id is None:
            session_id = str(uuid.uuid4())
        else:
            if not isinstance(session_id, str) or "/" in session_id or "\\" in session_id or ".." in session_id:
                raise ValueError("Invalid session identifier.")
            session_id = str(session_id).strip()

        # Starting the same session twice must not refresh a mutable default.
        if self.get_session(session_id) is not None:
            return session_id
        production_pin = self.production_pin_factory() if self.production_pin_factory else None
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        session_data = {
            "session_id": session_id,
            "created_at": timestamp,
            "session_folder": os.path.join(
                self.base_sessions_dir, f"session_{timestamp}_{session_id[:8]}"
            ),
            "upload_folder": None,
            "processed_folder": None,
            "inverted_folder": None,
            "tps_folder": None,
            "image_download_folder": None,
            "outputs_folder": None,
        }

        # Create session folder and subfolders
        self.ensure_directory_exists(session_data["session_folder"])

        # Create session-specific subfolders
        session_data["upload_folder"] = os.path.join(
            session_data["session_folder"], "uploads"
        )
        session_data["processed_folder"] = os.path.join(
            session_data["session_folder"], "processed"
        )
        session_data["inverted_folder"] = os.path.join(
            session_data["session_folder"], "inverted"
        )
        session_data["tps_folder"] = os.path.join(session_data["session_folder"], "tps")
        session_data["image_download_folder"] = os.path.join(
            session_data["session_folder"], "annotated"
        )
        session_data["outputs_folder"] = os.path.join(
            session_data["session_folder"], "outputs"
        )

        for folder in [
            session_data["upload_folder"],
            session_data["processed_folder"],
            session_data["inverted_folder"],
            session_data["tps_folder"],
            session_data["image_download_folder"],
            session_data["outputs_folder"],
        ]:
            self.ensure_directory_exists(folder)

        if production_pin is not None:
            try:
                from backend.production_selection import save_session_pin
            except ImportError:
                from production_selection import save_session_pin
            try:
                save_session_pin(session_data["session_folder"], production_pin)
            except Exception:
                # A partial new session must not reload as an unpinned legacy one.
                shutil.rmtree(session_data["session_folder"])
                raise
        self.active_sessions[session_id] = session_data
        logger.info(
            f"Created new session: {session_id} at {session_data['session_folder']}"
        )

        return session_id

    def get_session(self, session_id: str) -> Optional[Dict]:
        with self._session_lock:
            return self._get_session(session_id)

    def _get_session(self, session_id: str) -> Optional[Dict]:
        """
        Get session data by session ID.

        Args:
            session_id (str): Session ID

        Returns:
            dict: Session data or None if not found
        """
        if session_id in self.active_sessions:
            return self.active_sessions[session_id]

        # Try to load session from filesystem if not in memory
        return self._load_session_from_filesystem(session_id)

    def _load_session_from_filesystem(self, session_id: str) -> Optional[Dict]:
        """
        Load session data from filesystem if it exists.

        Args:
            session_id (str): Session ID

        Returns:
            dict: Session data or None if not found
        """
        session_folder = self.find_session_folder(session_id[:8])
        if not session_folder:
            return None

        parsed = self.parse_session_folder_name(os.path.basename(session_folder))

        # Reconstruct session data
        session_data = {
            "session_id": session_id,
            "created_at": parsed[0] if parsed else "",
            "session_folder": session_folder,
            "upload_folder": os.path.join(session_folder, "uploads"),
            "processed_folder": os.path.join(session_folder, "processed"),
            "inverted_folder": os.path.join(session_folder, "inverted"),
            "tps_folder": os.path.join(session_folder, "tps"),
            "image_download_folder": os.path.join(session_folder, "annotated"),
            "outputs_folder": os.path.join(session_folder, "outputs"),
        }

        # Ensure all subfolders exist
        for folder in [
            session_data["upload_folder"],
            session_data["processed_folder"],
            session_data["inverted_folder"],
            session_data["tps_folder"],
            session_data["image_download_folder"],
            session_data["outputs_folder"],
        ]:
            self.ensure_directory_exists(folder)

        self.active_sessions[session_id] = session_data
        logger.info(f"Loaded existing session: {session_id}")
        return session_data

    def clear_session(self, session_id: str) -> Dict:
        """
        Clear all files for a specific session.

        Args:
            session_id (str): Session ID to clear

        Returns:
            dict: Results of the clearing operation
        """
        session_data = self.get_session(session_id)
        if not session_data:
            return {"success": False, "error": f"Session {session_id} not found"}

        cleared_items = []
        errors = []

        # Clear session folder contents
        session_folder = session_data["session_folder"]

        try:
            if os.path.exists(session_folder):
                item_count = 0
                for root, dirs, files in os.walk(session_folder):
                    item_count += len(files)

                if item_count > 0:
                    # Clear all files in the session folder but keep the folder structure
                    for root, dirs, files in os.walk(session_folder):
                        for file in files:
                            if root == session_folder and file == "production-model.json":
                                continue  # Clearing images never repins the session default.
                            file_path = os.path.join(root, file)
                            try:
                                os.unlink(file_path)
                            except Exception as file_error:
                                logger.warning(
                                    f"Could not delete {file_path}: {str(file_error)}"
                                )
                                errors.append(f"Could not delete {file}")

                    cleared_items.append(
                        f"{item_count} files from session {session_id[:8]}"
                    )
                    logger.info(f"Cleared {item_count} files from session {session_id}")
                else:
                    cleared_items.append(f"Session {session_id[:8]} was already empty")
            else:
                cleared_items.append(f"Session {session_id[:8]} folder not found")

        except Exception as e:
            logger.error(f"Error clearing session {session_id}: {str(e)}")
            errors.append(f"Error clearing session: {str(e)}")

        # Clear any output files in the runtime data root that might be related to this session
        try:
            backend_dir = self.runtime_root
            root_files_cleared = 0
            for filename in os.listdir(backend_dir):
                if filename.startswith("output_") and (
                    filename.endswith(".xml")
                    or filename.endswith(".csv")
                    or filename.endswith(".tps")
                    or filename.endswith(".bak")
                ):
                    try:
                        file_path = os.path.join(backend_dir, filename)
                        os.unlink(file_path)
                        root_files_cleared += 1
                    except Exception as file_error:
                        logger.warning(
                            f"Could not delete {filename}: {str(file_error)}"
                        )
                        errors.append(f"Could not delete {filename}")

            if root_files_cleared > 0:
                cleared_items.append(
                    f"{root_files_cleared} output files from backend root"
                )

        except Exception as root_error:
            logger.error(f"Error clearing root directory files: {str(root_error)}")
            errors.append(f"Error clearing root directory files: {str(root_error)}")

        result = {
            "success": True,
            "session_id": session_id,
            "cleared_items": cleared_items,
        }

        if errors:
            result["warnings"] = errors

        return result

    def list_sessions(self) -> List[Dict]:
        """
        List all available sessions.

        Returns:
            list: List of session information
        """
        sessions = []

        for timestamp, session_id_part, folder_name, session_folder in self.session_folders():
            # Count files in session
            file_count = 0
            for root, dirs, files in os.walk(session_folder):
                file_count += len(files)

            sessions.append(
                {
                    "session_id_short": session_id_part,
                    "created_at": timestamp,
                    "folder_name": folder_name,
                    "session_folder": session_folder,
                    "file_count": file_count,
                }
            )

        return sessions

    def delete_session(self, session_id: str) -> Dict:
        """
        Completely delete a session and its folder.

        Args:
            session_id (str): Session ID to delete

        Returns:
            dict: Results of the deletion operation
        """
        session_data = self.get_session(session_id)
        if not session_data:
            return {"success": False, "error": f"Session {session_id} not found"}

        session_folder = session_data["session_folder"]

        try:
            if os.path.exists(session_folder):
                shutil.rmtree(session_folder)
                logger.info(f"Deleted session folder: {session_folder}")

                # Remove from active sessions
                if session_id in self.active_sessions:
                    del self.active_sessions[session_id]

                return {
                    "success": True,
                    "message": f"Session {session_id[:8]} deleted successfully",
                }
            else:
                return {
                    "success": False,
                    "error": f"Session folder not found: {session_folder}",
                }

        except Exception as e:
            logger.error(f"Error deleting session {session_id}: {str(e)}")
            return {"success": False, "error": f"Error deleting session: {str(e)}"}
    def get_metadata(self, session_id: str) -> Dict:
        """Get session metadata from metadata.json."""
        session_data = self.get_session(session_id)
        if not session_data:
            return {}

        metadata_path = os.path.join(session_data["session_folder"], "metadata.json")
        if os.path.exists(metadata_path):
            try:
                with open(metadata_path, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Error reading metadata for session {session_id}: {e}")
        
        return {"image_views": {}}

    def save_metadata(self, session_id: str, metadata: Dict):
        """Save session metadata to metadata.json."""
        session_data = self.get_session(session_id)
        if not session_data:
            return

        metadata_path = os.path.join(session_data["session_folder"], "metadata.json")
        try:
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=4)
        except Exception as e:
            logger.error(f"Error saving metadata for session {session_id}: {e}")

    def update_image_view_type(self, session_id: str, filename: str, view_type: str, *, only_if_missing=False):
        """Keep concurrent uploads from dropping one another's view assignments."""
        with self._session_lock:
            metadata = self.get_metadata(session_id)
            views = metadata.setdefault("image_views", {})
            if only_if_missing and filename in views:
                return
            views[filename] = view_type
            self.save_metadata(session_id, metadata)
