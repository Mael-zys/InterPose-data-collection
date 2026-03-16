import jsonlines
import os
from tqdm import tqdm
import subprocess


def check_dirs(dirs):
    if not os.path.exists(dirs):
        os.makedirs(dirs, exist_ok=True)


class Cutvideos():
    def __init__(self, metafile, workdir):
        self.workdir = workdir
        self.metafile = metafile
        self.metas = self.loadmetas()

    def loadmetas(self):
        metas = []
        with open(self.metafile, 'r') as f:
            for l in jsonlines.Reader(f):
                metas.append(l)
        return metas

    def hhmmss(self, timestamp1, timestamp2):
        hh,mm,s = timestamp1.split(':')
        ss,ms = s.split('.')
        timems1 = 3600*1000*int((hh)) +  60*1000*int(mm) + 1000*int(ss) + int(ms)
        hh,mm,s = timestamp2.split(':')
        ss,ms = s.split('.')
        timems2 = 3600*1000*int((hh)) +  60*1000*int(mm) + 1000*int(ss) + int(ms)
        dur = (timems2 - timems1)/1000
        return str(dur)

    def run(self, cmd):
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out, _ = proc.communicate()
        return out.decode('utf-8')

    def extract_single_clip(self,sb, in_filepath, out_filepath):
        cmd = ['ffmpeg', '-ss', sb[0], '-t', self.hhmmss(sb[0], sb[1]),'-accurate_seek', '-i', in_filepath, '-c', 'copy',
            '-avoid_negative_ts', '1', '-reset_timestamps', '1',
            '-y', '-hide_banner', '-loglevel', 'panic', '-map', '0',out_filepath]
        self.run(cmd)
        if not os.path.isfile(out_filepath):
            raise Exception(f"{out_filepath}: ffmpeg clip extraction failed")

    def extract_clips(self, meta):
        clips = meta['clip']
        vid = meta['video_id']
        outfolder = os.path.join(self.workdir)
        check_dirs(outfolder)
        result = []
        # try:
        for c in clips:
            self.extract_single_clip(c['span'], os.path.join(self.workdir, vid + '.mp4'), os.path.join(outfolder, c['clip_id']))
            result.append(c['clip_id'])
        os.remove(os.path.join(self.workdir, vid + '.mp4'))
        # except:
        #     pass

        return result

    def extract_all_clip(self):
        results = []
        for v in tqdm(self.metas):
            result = self.extract_clips(v)
            results.extend(result)
