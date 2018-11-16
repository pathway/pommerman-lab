import os

def list_files_by_age(search_dir):

    # list files in order of age
    os.chdir(search_dir)
    files = filter(os.path.isfile, os.listdir(search_dir))
    files = [os.path.join(search_dir, f) for f in files] # add path to each file
    files.sort(key=lambda x: os.path.getmtime(x))
    return files

folder = "/SRC/pathway/pommerman-playground/pommerman/resources"
files = list_files_by_age(folder)
print(files)  # newest at end
