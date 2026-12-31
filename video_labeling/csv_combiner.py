from static_values import *

wait_list = []

def update_list():
    data = None
    with open(FINAL_CVS_DIR, "r") as file:
        data = file.read()

    with open(FINAL_CVS_DIR, "w") as final_file:
        for file in wait_list:
            with open(file, "r") as new_file:
                new_data = new_file.read()

            data += "\n" + new_data

        final_file.write(data)
     wait_list.clear()
