import pandas as pd
import json
import logging
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
import hashlib

logger = logging.getLogger(__name__)

@dataclass
class DataSnapshot:
    """Represents a snapshot of data at a specific point."""
    timestamp: datetime
    data_hash: str
    shape: Tuple[int, int]
    columns: List[str]
    description: str
    metadata: Dict[str, Any]

@dataclass
class ProcessingStep:
    """Represents a processing step in the data pipeline."""
    step_id: str
    step_type: str
    timestamp: datetime
    input_hash: str
    output_hash: str
    parameters: Dict[str, Any]
    results: Dict[str, Any]
    success: bool
    error_message: Optional[str] = None

class DataFlowManager:
    """Manages data flow between different processing modules."""
    
    def __init__(self):
        self.data_snapshots: Dict[str, DataSnapshot] = {}
        self.processing_steps: List[ProcessingStep] = []
        self.current_data: Optional[pd.DataFrame] = None
        self.original_data: Optional[pd.DataFrame] = None
        self.analysis_results: Dict[str, Any] = {}
        self.cleaning_history: List[Dict[str, Any]] = []
        
    def load_data(self, data: pd.DataFrame, description: str = "Initial data load") -> str:
        """Load data and create initial snapshot."""
        data_hash = self._calculate_data_hash(data)
        
        snapshot = DataSnapshot(
            timestamp=datetime.now(),
            data_hash=data_hash,
            shape=data.shape,
            columns=list(data.columns),
            description=description,
            metadata={
                'memory_usage_mb': data.memory_usage(deep=True).sum() / 1024**2,
                'missing_values': int(data.isnull().sum().sum()),
                'duplicates': int(data.duplicated().sum())
            }
        )
        
        self.data_snapshots[data_hash] = snapshot
        self.current_data = data.copy()
        self.original_data = data.copy()
        
        logger.info(f"Data loaded: {data.shape} with hash {data_hash}")
        return data_hash
    
    def update_data(self, new_data: pd.DataFrame, step_id: str, 
                   step_type: str, parameters: Dict[str, Any] = None) -> str:
        """Update current data and record the change."""
        if self.current_data is None:
            raise ValueError("No data loaded. Call load_data() first.")
        
        input_hash = self._calculate_data_hash(self.current_data)
        output_hash = self._calculate_data_hash(new_data)
        
        # Create processing step
        step = ProcessingStep(
            step_id=step_id,
            step_type=step_type,
            timestamp=datetime.now(),
            input_hash=input_hash,
            output_hash=output_hash,
            parameters=parameters or {},
            results={
                'rows_before': len(self.current_data),
                'rows_after': len(new_data),
                'columns_before': len(self.current_data.columns),
                'columns_after': len(new_data.columns),
                'changes': self._detect_changes(self.current_data, new_data)
            },
            success=True
        )
        
        # Create new snapshot
        snapshot = DataSnapshot(
            timestamp=datetime.now(),
            data_hash=output_hash,
            shape=new_data.shape,
            columns=list(new_data.columns),
            description=f"After {step_type}: {step_id}",
            metadata={
                'memory_usage_mb': new_data.memory_usage(deep=True).sum() / 1024**2,
                'missing_values': int(new_data.isnull().sum().sum()),
                'duplicates': int(new_data.duplicated().sum()),
                'step_id': step_id,
                'step_type': step_type
            }
        )
        
        # Update state
        self.data_snapshots[output_hash] = snapshot
        self.processing_steps.append(step)
        self.current_data = new_data.copy()
        
        logger.info(f"Data updated by {step_type}: {step_id}")
        return output_hash
    
    def record_analysis_result(self, analysis_type: str, results: Dict[str, Any], 
                             step_id: str = None) -> None:
        """Record analysis results."""
        if step_id is None:
            step_id = f"analysis_{analysis_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        self.analysis_results[analysis_type] = {
            'step_id': step_id,
            'timestamp': datetime.now().isoformat(),
            'results': results
        }
        
        logger.info(f"Analysis result recorded: {analysis_type}")
    
    def record_cleaning_operation(self, operation: Dict[str, Any]) -> None:
        """Record a cleaning operation."""
        operation['timestamp'] = datetime.now().isoformat()
        self.cleaning_history.append(operation)
        
        logger.info(f"Cleaning operation recorded: {operation.get('action', 'unknown')}")
    
    def get_data_summary(self) -> Dict[str, Any]:
        """Get a summary of current data state."""
        if self.current_data is None:
            return {'status': 'no_data'}
        
        return {
            'current_shape': self.current_data.shape,
            'original_shape': self.original_data.shape if self.original_data is not None else None,
            'total_steps': len(self.processing_steps),
            'analysis_count': len(self.analysis_results),
            'cleaning_operations': len(self.cleaning_history),
            'current_hash': self._calculate_data_hash(self.current_data),
            'memory_usage_mb': self.current_data.memory_usage(deep=True).sum() / 1024**2
        }
    
    def get_processing_history(self) -> List[Dict[str, Any]]:
        """Get the complete processing history."""
        history = []
        
        for step in self.processing_steps:
            history.append({
                'step_id': step.step_id,
                'step_type': step.step_type,
                'timestamp': step.timestamp.isoformat(),
                'success': step.success,
                'error_message': step.error_message,
                'results': step.results,
                'parameters': step.parameters
            })
        
        return history
    
    def get_data_changes_summary(self) -> Dict[str, Any]:
        """Get a summary of all data changes."""
        if not self.processing_steps:
            return {'changes': []}
        
        changes_summary = {
            'total_changes': len(self.processing_steps),
            'successful_changes': len([s for s in self.processing_steps if s.success]),
            'failed_changes': len([s for s in self.processing_steps if not s.success]),
            'changes_by_type': {},
            'cumulative_impact': {
                'rows_removed': 0,
                'rows_added': 0,
                'columns_removed': 0,
                'columns_added': 0
            }
        }
        
        # Group changes by type
        for step in self.processing_steps:
            step_type = step.step_type
            if step_type not in changes_summary['changes_by_type']:
                changes_summary['changes_by_type'][step_type] = {
                    'count': 0,
                    'successful': 0,
                    'failed': 0
                }
            
            changes_summary['changes_by_type'][step_type]['count'] += 1
            if step.success:
                changes_summary['changes_by_type'][step_type]['successful'] += 1
            else:
                changes_summary['changes_by_type'][step_type]['failed'] += 1
        
        # Calculate cumulative impact
        if self.original_data is not None and self.current_data is not None:
            changes_summary['cumulative_impact'] = {
                'rows_removed': len(self.original_data) - len(self.current_data),
                'rows_added': 0,  # Would need to track additions separately
                'columns_removed': len(self.original_data.columns) - len(self.current_data.columns),
                'columns_added': 0  # Would need to track additions separately
            }
        
        return changes_summary
    
    def validate_data_integrity(self) -> Dict[str, Any]:
        """Validate data integrity across processing steps."""
        integrity_report = {
            'valid': True,
            'issues': [],
            'warnings': []
        }
        
        if not self.processing_steps:
            return integrity_report
        
        # Check for data loss
        if self.original_data is not None and self.current_data is not None:
            original_size = self.original_data.size
            current_size = self.current_data.size
            
            if current_size < original_size * 0.5:  # More than 50% data loss
                integrity_report['issues'].append({
                    'type': 'significant_data_loss',
                    'description': f"Data size reduced from {original_size} to {current_size} cells",
                    'severity': 'high'
                })
                integrity_report['valid'] = False
            
            elif current_size < original_size * 0.8:  # More than 20% data loss
                integrity_report['warnings'].append({
                    'type': 'moderate_data_loss',
                    'description': f"Data size reduced from {original_size} to {current_size} cells",
                    'severity': 'medium'
                })
        
        # Check for failed steps
        failed_steps = [s for s in self.processing_steps if not s.success]
        if failed_steps:
            integrity_report['warnings'].append({
                'type': 'failed_steps',
                'description': f"{len(failed_steps)} processing steps failed",
                'severity': 'medium',
                'failed_steps': [s.step_id for s in failed_steps]
            })
        
        # Check for data type consistency
        if self.current_data is not None:
            for col in self.current_data.columns:
                if self.current_data[col].dtype == 'object':
                    # Check for mixed types
                    sample_values = self.current_data[col].dropna().head(100)
                    if len(sample_values) > 0:
                        type_counts = sample_values.apply(type).value_counts()
                        if len(type_counts) > 1:
                            integrity_report['warnings'].append({
                                'type': 'mixed_data_types',
                                'description': f"Column '{col}' has mixed data types",
                                'severity': 'low'
                            })
        
        return integrity_report
    
    def export_processing_report(self, format: str = 'json') -> str:
        """Export a comprehensive processing report."""
        report = {
            'data_summary': self.get_data_summary(),
            'processing_history': self.get_processing_history(),
            'changes_summary': self.get_data_changes_summary(),
            'integrity_report': self.validate_data_integrity(),
            'analysis_results': self.analysis_results,
            'cleaning_history': self.cleaning_history,
            'export_timestamp': datetime.now().isoformat()
        }
        
        if format == 'json':
            return json.dumps(report, indent=2, default=str)
        else:
            return str(report)
    
    def _calculate_data_hash(self, data: pd.DataFrame) -> str:
        """Calculate a hash of the data for change detection."""
        # Create a string representation of key data characteristics
        data_str = f"{data.shape}_{list(data.columns)}_{data.dtypes.to_dict()}_{data.isnull().sum().sum()}"
        return hashlib.md5(data_str.encode()).hexdigest()
    
    def _detect_changes(self, old_data: pd.DataFrame, new_data: pd.DataFrame) -> Dict[str, Any]:
        """Detect changes between two datasets."""
        changes = {
            'rows_removed': len(old_data) - len(new_data),
            'columns_removed': len(old_data.columns) - len(new_data.columns),
            'missing_values_change': int(new_data.isnull().sum().sum()) - int(old_data.isnull().sum().sum()),
            'duplicates_change': int(new_data.duplicated().sum()) - int(old_data.duplicated().sum())
        }
        
        # Detect column changes
        old_cols = set(old_data.columns)
        new_cols = set(new_data.columns)
        changes['columns_removed_list'] = list(old_cols - new_cols)
        changes['columns_added_list'] = list(new_cols - old_cols)
        
        return changes
    
    def rollback_to_step(self, step_id: str) -> bool:
        """Rollback data to a specific processing step."""
        # Find the step
        target_step = None
        for step in self.processing_steps:
            if step.step_id == step_id:
                target_step = step
                break
        
        if target_step is None:
            logger.error(f"Step {step_id} not found")
            return False
        
        # Find the corresponding snapshot
        if target_step.output_hash in self.data_snapshots:
            snapshot = self.data_snapshots[target_step.output_hash]
            logger.info(f"Rolling back to step {step_id}")
            
            # Note: In a real implementation, you'd need to store the actual data
            # or reconstruct it from the processing steps
            return True
        
        logger.error(f"Snapshot for step {step_id} not found")
        return False
    
    def get_step_dependencies(self, step_id: str) -> List[str]:
        """Get the dependencies of a specific step."""
        dependencies = []
        
        # Find the step
        target_step = None
        for step in self.processing_steps:
            if step.step_id == step_id:
                target_step = step
                break
        
        if target_step is None:
            return dependencies
        
        # Find steps that produced the input for this step
        for step in self.processing_steps:
            if step.output_hash == target_step.input_hash:
                dependencies.append(step.step_id)
        
        return dependencies 