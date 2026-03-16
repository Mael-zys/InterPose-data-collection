import re

def generate_video_gallery_html(sections):
    """
    Generate an HTML page with YouTube, local, and Google Drive videos organized in sections.

    Args:
        sections (dict): Dictionary where keys are section names and values are lists of dicts
                         with 'url', optional 'title', and optional 'caption'

    Returns:
        str: HTML content as a string
    """
    html = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Video Gallery</title>
        <style>
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                margin: 0;
                padding: 20px;
                background-color: #f5f5f5;
                color: #333;
            }
            .container {
                max-width: 1200px;
                margin: 0 auto;
            }
            h1 {
                text-align: center;
                color: #2c3e50;
                margin-bottom: 30px;
            }
            h2 {
                color: #3498db;
                border-bottom: 2px solid #3498db;
                padding-bottom: 10px;
                margin-top: 40px;
            }
            .video-grid {
                display: grid;
                grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
                gap: 20px;
                margin-top: 20px;
            }
            .video-container {
                background: white;
                border-radius: 8px;
                overflow: hidden;
                box-shadow: 0 4px 6px rgba(0,0,0,0.1);
                transition: transform 0.3s ease;
            }
            .video-container:hover {
                transform: translateY(-5px);
            }
            .video-wrapper {
                position: relative;
                padding-bottom: 56.25%;
                height: 0;
                overflow: hidden;
            }
            .video-wrapper iframe,
            .video-wrapper video {
                position: absolute;
                top: 0;
                left: 0;
                width: 100%;
                height: 100%;
                border: 0;
            }
            .video-info {
                padding: 12px;
            }
            .video-title {
                font-size: 16px;
                margin: 0 0 8px 0;
                overflow: hidden;
                text-overflow: ellipsis;
                white-space: nowrap;
            }
            .video-caption {
                font-size: 14px;
                color: #666;
                margin: 0;
                line-height: 1.4;
            }
            .navigation {
                position: sticky;
                top: 0;
                background: #2c3e50;
                padding: 10px 0;
                margin-bottom: 20px;
                z-index: 100;
            }
            .nav-links {
                display: flex;
                justify-content: center;
                flex-wrap: wrap;
                gap: 15px;
            }
            .nav-link {
                color: white;
                text-decoration: none;
                padding: 5px 10px;
                border-radius: 4px;
                transition: background-color 0.3s;
            }
            .nav-link:hover {
                background-color: #3498db;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Video Gallery</h1>
            <div class="navigation">
                <div class="nav-links">
    """

    for section_name in sections.keys():
        section_id = section_name.lower().replace(' ', '-')
        html += f'                    <a href="#{section_id}" class="nav-link">{section_name}</a>\n'

    html += """
                </div>
            </div>
    """

    for section_name, video_items in sections.items():
        section_id = section_name.lower().replace(' ', '-')
        html += f'            <h2 id="{section_id}">{section_name}</h2>\n'
        html += '            <div class="video-grid">\n'

        for i, item in enumerate(video_items):
            url = item.get("url")
            title = item.get("title", f"Video {i+1}")
            caption = item.get("caption", "")
            video_embed = ""
            wrapper_class = "video-wrapper"

            # YouTube videos
            if "youtube.com/watch?v=" in url or "youtu.be/" in url:
                if "youtube.com/watch?v=" in url:
                    video_id = url.split("watch?v=")[1].split("&")[0]
                else:
                    video_id = url.split("youtu.be/")[1].split("?")[0]
                embed_url = f"https://www.youtube.com/embed/{video_id}"
                video_embed = f'<iframe src="{embed_url}" allowfullscreen allow="fullscreen"></iframe>'

            # Google Drive videos
            elif "drive.google.com" in url:
                match = re.search(r'/d/([a-zA-Z0-9_-]+)', url)
                if not match:
                    match = re.search(r'id=([a-zA-Z0-9_-]+)', url)
                if match:
                    drive_id = match.group(1)
                    embed_url = f"https://drive.google.com/file/d/{drive_id}/preview"
                    # Here we use a fixed-height container, no wrapper
                    video_embed = (
                        f'<iframe src="{embed_url}" allow="autoplay; fullscreen" allowfullscreen '
                        f'style="width: 100%; height: 360px; border:0;"></iframe>'
                    )
                    wrapper_class = ""  # No wrapper needed
                else:
                    video_embed = '<div style="padding: 20px;">Invalid Google Drive link</div>'
                    wrapper_class = ""

            # Local video files
            else:
                video_embed = (
                    f'<video controls><source src="{url}" type="video/mp4">'
                    'Your browser does not support the video tag.</video>'
                )

            caption_html = f'<p class="video-caption">{caption}</p>' if caption else ''

            html += f"""
                <div class="video-container">
                    {'<div class="' + wrapper_class + '">' if wrapper_class else ''}
                        {video_embed}
                    {'</div>' if wrapper_class else ''}
                    <div class="video-info">
                        <h3 class="video-title">{title}</h3>
                        {caption_html}
                    </div>
                </div>
            """

        html += '            </div>\n'

    html += """
        </div>
    </body>
    </html>
    """
    return html


def save_video_gallery(sections, output_file="video_gallery.html"):
    html_content = generate_video_gallery_html(sections)
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"Gallery saved to {output_file}")


if __name__ == "__main__":  
    video_sections = {
        "Sample Section": [
            {
                "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                "title": "YouTube Video",
                "caption": "This is a sample caption for the YouTube video.\nIt can be multiline and descriptive."
            },
            {
                "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                "title": "Local Video",
                "caption": "Local video caption goes here."
            }
        ]
    }

    # from utils.analyze_results.count_statistics import random_sample_videos
    # video_sections = {}
    # section_names = ['quick_check_filtered', 'downloaded']
    # for section in section_names:
    #     video_list = random_sample_videos(date='2025-04-10', status=section, sample_number=10)
    #     video_sections[section] = video_list

    save_video_gallery(video_sections, "fixed_video_gallery.html")  
    