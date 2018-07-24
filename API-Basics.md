The Nearist GpuClient API is pretty straightforward.

The basic commands are:
* `open(ip_address, port_number, api_key)` - Establish a connection to the Nearist GPU server.
    * `open` should always be called using a `with` statement to ensure the connection is properly closed when your code exits.
* `load_dataset_file(filename, dataset_name, metric)` - Load your dataset vectors, i.e., the vectors to be searched.
    * Vectors are stored on disk using either the Numpy (.npy) or HDF5 (.h5) file formats and transferred to the server using SFTP.
    * The supported metrics are 'L2' (squared L2 distance) or 'IP' (the inner-product, which yields cosine similarity if the vectors are all normalized).
* `distances, indexes = query(query_vectors, k)` - Submit one or more query vectors for k-nn search.
    * The number of neighbors returned, `k`, can be any value up to 1,024.

Additional documentation can be found in the function header comments in `GpuClient.py`.
