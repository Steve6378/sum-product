import re

def process_experiment_file(input_filename, output_filename):
    # Add errors='replace' to substitute undecodable characters
    with open(input_filename, 'r', encoding='utf-8', errors='replace') as infile:
        content = infile.read()
    
    # Split the content by experiment
    experiments = re.split(r'={50,}\nExperiment:', content)
    
    if len(experiments) > 1:
        # First element might be empty or partial
        experiments = ['Experiment:' + exp if i > 0 else exp for i, exp in enumerate(experiments)]
    
    output_lines = []
    
    for experiment in experiments:
        if not experiment.strip():
            continue
            
        # Extract experiment header
        header_match = re.search(r'Experiment: (w=[\d.]+, N=[\d,]+)', experiment)
        if header_match:
            header = header_match.group(1)
            output_lines.append(f"==================================================")
            output_lines.append(f"Experiment: {header}")
            output_lines.append(f"==================================================")
        
        # Extract ps line
        ps_match = re.search(r'ps = \[([\d, ]+)\]', experiment)
        if ps_match:
            output_lines.append(f"ps = [{ps_match.group(1)}]")
        
        # Extract Total wild numbers found
        wild_numbers_match = re.search(r'Total wild numbers found: ([\d,]+)', experiment)
        if wild_numbers_match:
            output_lines.append(f"Total wild numbers found: {wild_numbers_match.group(1)}")
        
        # Extract Density
        density_match = re.search(r'Density: ([\d.]+)', experiment)
        if density_match:
            output_lines.append(f"Density: {density_match.group(1)}")
        
        # Extract unique sums and products
        unique_values_match = re.search(r'Found ([\d,]+) unique sums and ([\d,]+) unique products', experiment)
        if unique_values_match:
            sums = unique_values_match.group(1)
            products = unique_values_match.group(2)
            output_lines.append(f"Found {sums} unique sums and {products} unique products")
        
        # Extract s bigger or m bigger
        bigger_match = re.search(r'(s bigger|m bigger)', experiment)
        if bigger_match:
            output_lines.append(bigger_match.group(1))
        
        # Extract s/m ratio
        sm_ratio_match = re.search(r's/m: ([\d.]+)', experiment)
        if sm_ratio_match:
            output_lines.append(f"s/m: {sm_ratio_match.group(1)}")
        
        # Extract ratio
        ratio_match = re.search(r'ratio: ([\d.]+)', experiment)
        if ratio_match:
            output_lines.append(f"ratio: {ratio_match.group(1)}")
        
        output_lines.append("")  # Add a blank line between experiments
    
    # Write to output file
    with open(output_filename, 'w') as outfile:
        outfile.write('\n'.join(output_lines))
    
    print(f"Processing complete. Output written to {output_filename}")

# Example usage
if __name__ == "__main__":
    input_file = "Extreme Values MagicML Output.txt"  # Change this to your actual input file
    output_file = "wild_numbers_results.txt"     # Change this to your desired output file
    process_experiment_file(input_file, output_file)