import os
import json
import time
import random
import logging
from filelock import FileLock

class URLTracker:
    def __init__(self, tracker_file="processed_urls.json", lock_timeout=60, logger=None):
        self.tracker_file = tracker_file
        self.lock_file = f"{tracker_file}.lock"
        self.lock_timeout = lock_timeout
        self.logger = logger or logging.getLogger(__name__)
        
        # Ensure tracking file exists
        if not os.path.exists(self.tracker_file):
            with open(self.tracker_file, 'w') as f:
                f.write('{}')
    
    def _load_processed_urls(self):
        with FileLock(self.lock_file, timeout=self.lock_timeout):
            try:
                with open(self.tracker_file, 'r') as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError) as e:
                self.logger.error(f"Error loading URL tracker file: {e}")
                return {}
    
    def _save_processed_urls(self, data):
        temp_file = f"{self.tracker_file}.{os.getpid()}.tmp"
        with FileLock(self.lock_file, timeout=self.lock_timeout):
            try:
                # print(data)
                with open(temp_file, 'w') as f:
                    json.dump(data, f, indent=2)
                os.replace(temp_file, self.tracker_file)  # Atomic file replacement
                return True
            except IOError as e:
                self.logger.error(f"Error saving URL tracker file: {e}")
                return False
            finally:
                # Ensure temporary file is cleaned up
                if os.path.exists(temp_file):
                    try:
                        os.remove(temp_file)
                    except OSError:
                        pass
    
    def is_processed(self, url, category=None):
        data = self._load_processed_urls()
        
        if category:
            return category in data and url in data[category]
        
        for cat in data:
            if url in data[cat]:
                return True
        return False
    
    def mark_as_processed(self, url, category="default", metadata=None, retry_attempts=3):
        for attempt in range(retry_attempts):
            try:
                data = self._load_processed_urls()
                
                if category not in data:
                    data[category] = {}
                    
                if metadata:
                    data[category][url] = metadata
                else:
                    data[category][url] = True
                
                if self._save_processed_urls(data):
                    return True
                    
            except Exception as e:
                self.logger.warning(f"Attempt {attempt+1} failed: {e}")
                time.sleep(random.uniform(0.1, 0.5) * (attempt + 1))  # Exponential backoff
                
        return False
    
    def get_processed_count(self, category=None):
        data = self._load_processed_urls()
        
        if category:
            return len(data.get(category, {}))
        
        total = 0
        for cat in data:
            total += len(data[cat])
        return total
    
    def get_metadata(self, url, category=None):
        data = self._load_processed_urls()
        
        if category:
            if category in data and url in data[category]:
                return data[category][url]
        else:
            for cat in data:
                if url in data[cat]:
                    return data[cat][url]
        return None
    
    def reserve_url(self, url, category="default", process_id=None, max_age=3600*10):
        if not process_id:
            process_id = os.getpid()
            
        current_time = time.time()
        
        for attempt in range(3):
            data = self._load_processed_urls()
            
            if category in data and url in data[category] and not isinstance(data[category][url], dict):
                return False
                
            if category in data and url in data[category] and isinstance(data[category][url], dict):
                reservation = data[category][url]
                
                if "reserved_at" in reservation and current_time - reservation["reserved_at"] < max_age:
                    if reservation.get("process_id") == process_id:
                        return True
                    return False
            
            if category not in data:
                data[category] = {}
                
            data[category][url] = {
                "reserved_at": current_time,
                "process_id": process_id,
                "status": "reserved"
            }
            
            if self._save_processed_urls(data):
                self.logger.debug(f"Process {process_id} reserved URL: {url}")
                return True
                
            time.sleep(random.uniform(0.1, 0.3) * (attempt + 1))
            
        return False
    
    def complete_url(self, url, category="default", metadata=None, process_id=None):
        if not process_id:
            process_id = os.getpid()
            
        for attempt in range(3):
            data = self._load_processed_urls()
            
            if (category in data and url in data[category] and 
                isinstance(data[category][url], dict) and
                data[category][url].get("process_id") == process_id):
                
                if metadata:
                    # Preserve original process_id
                    original_data = data[category][url]
                    
                    # Merge new metadata with necessary original data
                    updated_data = metadata.copy()  # Create a copy to avoid modifying the original object
                    
                    # Ensure process_id is preserved
                    if "process_id" not in updated_data:
                        updated_data["process_id"] = process_id
                    
                    # If metadata doesn't have status but original data does, preserve it
                    if "status" not in updated_data and "status" in original_data:
                        updated_data["status"] = original_data["status"]
                    
                    # If metadata doesn't have reserved_at but original data does, preserve it
                    if "reserved_at" not in updated_data and "reserved_at" in original_data:
                        updated_data["reserved_at"] = original_data["reserved_at"]
                    
                    data[category][url] = updated_data
                else:
                    # If no metadata is provided, only update status and timestamp
                    data[category][url].update({
                        "processed_at": time.time(),
                        "status": "completed"
                    })
                
                if self._save_processed_urls(data):
                    self.logger.debug(f"Process {process_id} completed URL: {url}")
                    return True
            else:
                return False
                
            time.sleep(random.uniform(0.1, 0.3) * (attempt + 1))
            
        return False
    
    def release_url(self, url, category="default", process_id=None):
        if not process_id:
            process_id = os.getpid()
            
        for attempt in range(3):
            data = self._load_processed_urls()
            
            if (category in data and url in data[category] and 
                isinstance(data[category][url], dict) and
                data[category][url].get("process_id") == process_id):
                
                del data[category][url]
                
                if self._save_processed_urls(data):
                    self.logger.debug(f"Process {process_id} released URL: {url}")
                    return True
            else:
                return False
                
            time.sleep(random.uniform(0.1, 0.3) * (attempt + 1))
            
        return False
    
    def cleanup_stale_reservations(self, max_age=7200*10):
        current_time = time.time()
        cleaned_count = 0
        
        data = self._load_processed_urls()
        modified = False
        
        for category in data:
            urls_to_remove = []
            
            for url, info in data[category].items():
                if (isinstance(info, dict) and 
                    "reserved_at" in info and 
                    "status" in info and 
                    info["status"] == "reserved" and
                    current_time - info["reserved_at"] > max_age):
                    
                    urls_to_remove.append(url)
                    self.logger.info(f"Cleaning up stale reservation for URL: {url}, age: {current_time - info['reserved_at']} seconds")
            
            for url in urls_to_remove:
                del data[category][url]
                cleaned_count += 1
                modified = True
        
        if modified:
            self._save_processed_urls(data)
            
        return cleaned_count
    
    def get_all_urls(self, category=None, status=None):
        """Get all URLs, optionally filtered by category and status"""
        data = self._load_processed_urls()
        result = {}
        
        if category:
            categories = [category] if category in data else []
        else:
            categories = list(data.keys())
            
        for cat in categories:
            result[cat] = {}
            for url, info in data[cat].items():
                if status is None:
                    result[cat][url] = info
                elif isinstance(info, dict) and info.get("status") == status:
                    result[cat][url] = info
                
        return result


# Usage example
if __name__ == "__main__":
    import multiprocessing
    
    def process_url(url, process_name):
        tracker = URLTracker()
        pid = os.getpid()
        
        print(f"[{process_name}] Checking URL: {url}")
        
        # Skip if URL is already processed
        if tracker.is_processed(url):
            print(f"[{process_name}] URL already processed: {url}")
            return
        
        # Try to reserve the URL
        if not tracker.reserve_url(url, process_id=pid):
            print(f"[{process_name}] Failed to reserve URL: {url}")
            return
        
        try:
            # Simulate processing
            print(f"[{process_name}] Processing URL: {url}")
            time.sleep(random.uniform(1, 3))  # Random processing time
            
            # Mark URL as completed
            metadata = {
                "processed_at": time.time(),
                "processor": process_name,
                "status": "success"
            }
            
            if tracker.complete_url(url, metadata=metadata, process_id=pid):
                print(f"[{process_name}] Successfully processed URL: {url}")
            else:
                print(f"[{process_name}] Failed to mark URL as completed: {url}")
                
        except Exception as e:
            print(f"[{process_name}] Error processing URL {url}: {e}")
            # Release URL so other processes can handle it
            tracker.release_url(url, process_id=pid)
    
    # Create some test URLs
    test_urls = [
        "https://example.com/page1",
        "https://example.com/page2",
        "https://example.com/page3",
        "https://example.com/page4",
        "https://example.com/page5"
    ]
    
    # Create multiple processes to handle URLs concurrently
    processes = []
    for i in range(3):  # 3 concurrent processes
        for url in test_urls:
            p = multiprocessing.Process(
                target=process_url, 
                args=(url, f"Process-{i}")
            )
            processes.append(p)
            p.start()
    
    # Wait for all processes to complete
    for p in processes:
        p.join()
    
    # Display processing results
    tracker = URLTracker()
    print(f"\nProcessed URLs: {tracker.get_processed_count()}")
    
    for url in test_urls:
        metadata = tracker.get_metadata(url)
        if metadata:
            print(f"URL: {url} - Processed by: {metadata.get('processor', 'unknown')}")