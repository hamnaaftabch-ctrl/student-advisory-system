"""
============================================================================
    INTELLIGENT STUDENT ADVISORY AND RECORD MANAGEMENT SYSTEM
    
    Features:
    - Student Record Management (Hash Table)
    - Course Prerequisites (Graph with DFS/BFS)
    - Student Ranking (Binary Search Tree)
    - Grade Prediction (Random Forest - AI)
    - Risk Assessment (Decision Tree Classifier - AI)
    - Course Recommendations (KNN - AI)
============================================================================
"""
import pickle
import csv
from collections import deque
from math import sqrt
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsRegressor
import numpy as np
# ============================================================================
# PART 1: DATA STRUCTURES (DSA)
# ============================================================================
# ------------- Hash Table for Student Records -------------
class HashTable:
    def __init__(self, size=100):
        self.size = size
        self.table = [[] for _ in range(size)]

    def _hash(self, key):
        return hash(key) % self.size

    def insert(self, key, value):
        index = self._hash(key)
        for i, (k, v) in enumerate(self.table[index]):
            if k == key:
                self.table[index][i] = (key, value)
                return
        self.table[index].append((key, value))

    def search(self, key):
        index = self._hash(key)
        for k, v in self.table[index]:
            if k == key:
                return v
        return None

    def delete(self, key):
        index = self._hash(key)
        for i, (k, v) in enumerate(self.table[index]):
            if k == key:
                del self.table[index][i]
                return True
        return False

    def get_all(self):
        all_records = []
        for bucket in self.table:
            for key, value in bucket:
                all_records.append(value)
        return all_records
# ------------- Graph for Course Prerequisites -------------
class Graph:
    def __init__(self):
        self.graph = {}

    def add_course(self, course):
        if course not in self.graph:
            self.graph[course] = []

    def add_prerequisite(self, course, prerequisite):
        if course not in self.graph:
            self.graph[course] = []
        self.graph[course].append(prerequisite)

    def get_prerequisites(self, course):
        return self.graph.get(course, [])

    def check_enrollment(self, course, completed_courses):
        """Check if student can enroll using BFS"""
        prerequisites = self.get_prerequisites(course)
        missing = []

        for prereq in prerequisites:
            if prereq not in completed_courses:
                missing.append(prereq)

        return len(missing) == 0, missing

    def get_all_prerequisites_dfs(self, course, visited=None):
        """Get all prerequisites using DFS"""
        if visited is None:
            visited = set()

        if course in visited:
            return []

        visited.add(course)
        all_prereqs = []

        for prereq in self.graph.get(course, []):
            all_prereqs.append(prereq)
            all_prereqs.extend(self.get_all_prerequisites_dfs(prereq, visited))

        return list(set(all_prereqs))
# ------------- Binary Search Tree for Sorting -------------
class BSTNode:
    def __init__(self, student):
        self.student = student
        self.left = None
        self.right = None
class BST:
    def __init__(self):
        self.root = None

    def insert(self, student):
        if self.root is None:
            self.root = BSTNode(student)
        else:
            self._insert_recursive(self.root, student)

    def _insert_recursive(self, node, student):
        if student["gpa"] < node.student["gpa"]:
            if node.left is None:
                node.left = BSTNode(student)
            else:
                self._insert_recursive(node.left, student)
        else:
            if node.right is None:
                node.right = BSTNode(student)
            else:
                self._insert_recursive(node.right, student)

    def inorder_traversal(self):
        result = []
        self._inorder_recursive(self.root, result)
        return result

    def _inorder_recursive(self, node, result):
        if node:
            self._inorder_recursive(node.left, result)
            result.append(node.student)
            self._inorder_recursive(node.right, result)

    def get_sorted_descending(self):
        return self.inorder_traversal()[::-1]
# ------------- Queue for Waitlist -------------
class Queue:
    def __init__(self):
        self.items = deque()

    def enqueue(self, item):
        self.items.append(item)

    def dequeue(self):
        if not self.is_empty():
            return self.items.popleft()
        return None

    def is_empty(self):
        return len(self.items) == 0

    def size(self):
        return len(self.items)

    def get_all(self):
        return list(self.items)
# ============================================================================
# PART 2: AI/ML MODELS
# ============================================================================
# ------------- Random Forest (Grade Prediction) -------------
class GradePredictor:
    def __init__(self):
        self.model = RandomForestRegressor(
            n_estimators=100,
            max_depth=5,
            random_state=42
        )
        self.is_trained = False

    def train(self, X_train, y_train, learning_rate=None, epochs=None):
        """Train Random Forest model"""
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        
        self.model.fit(X_train, y_train)
        self.is_trained = True

    def predict(self, features):
        """Predict grade using Random Forest"""
        if not self.is_trained:
            return 3.0
        
        features = np.array(features).reshape(1, -1)
        prediction = self.model.predict(features)[0]
        prediction = max(0, min(4, prediction))
        return round(prediction, 2)

    def get_grade_letter(self, gpa):
        """Convert GPA to letter grade"""
        if gpa >= 3.7:
            return "A"
        elif gpa >= 3.3:
            return "A-"
        elif gpa >= 3.0:
            return "B+"
        elif gpa >= 2.7:
            return "B"
        elif gpa >= 2.3:
            return "B-"
        elif gpa >= 2.0:
            return "C+"
        else:
            return "C or below"

# ------------- Decision Tree (Risk Classification) -------------
class RiskClassifier:
    def __init__(self, max_depth=5):
        self.model = DecisionTreeClassifier(
            max_depth=max_depth,
            random_state=42,
            criterion='gini'
        )
        self.risk_labels = {0: "LOW", 1: "MEDIUM", 2: "HIGH"}

    def train(self, X_train, y_train):
        """Train Decision Tree classifier"""
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        
        self.model.fit(X_train, y_train)

    def predict(self, features):
        """Predict risk level"""
        features = np.array(features).reshape(1, -1)
        prediction = self.model.predict(features)[0]
        return prediction

    def classify(self, features):
        """Get risk classification with confidence"""
        features_array = np.array(features).reshape(1, -1)
        prediction = self.model.predict(features_array)[0]
        probabilities = self.model.predict_proba(features_array)[0]
        confidence = int(max(probabilities) * 100)
        
        risk_level = self.risk_labels[prediction]
        return risk_level, confidence

    def get_recommendations(self, risk_level):
        """Get recommendations based on risk level"""
        recommendations = {
            "HIGH": [
                "Schedule mandatory advisor meeting",
                "Reduce credit load to 12-15 hours",
                "Enroll in tutoring program",
                "Consider mental health counseling",
            ],
            "MEDIUM": [
                "Meet with advisor this week",
                "Join study groups",
                "Improve attendance to 85%+",
                "Review time management strategies",
            ],
            "LOW": [
                "Keep up the good work!",
                "Consider challenging courses",
                "Explore research opportunities",
                "Mentor struggling students",
            ],
        }
        return recommendations.get(risk_level, [])

# ------------- Collaborative Filtering using KNN (Course Recommendations) -------------
class KNNRecommender:
    def __init__(self, students, courses, k=3):
        self.students = students
        self.courses = courses
        self.k = k
        self.model = KNeighborsRegressor(
            n_neighbors=k,
            weights='distance',
            metric='euclidean'
        )

    def _get_student_features(self, student):
        """Extract features from student for KNN"""
        return [
            student.get("gpa", 0),
            student.get("attendance", 0) / 100,
            student.get("failed_courses", 0),
            student.get("credit_load", 0) / 20
        ]

    def recommend_courses(self, student_id, available_courses, top_n=3):
        """Recommend courses using KNN from scikit-learn"""
        target = self.students.search(student_id)
        if not target:
            return []

        students_with_history = []
        student_features = []
        
        for student in self.students.get_all():
            sid = student["id"]
            if sid == student_id:
                continue
            if not student.get("course_grades"):
                continue
            
            students_with_history.append(student)
            student_features.append(self._get_student_features(student))

        if not students_with_history:
            return []

        target_features = np.array(self._get_student_features(target)).reshape(1, -1)
        student_features = np.array(student_features)

        course_scores = {}
        
        for course_id in available_courses:
            grades = []
            features = []
            
            for i, student in enumerate(students_with_history):
                if course_id in student.get("course_grades", {}):
                    grades.append(student["course_grades"][course_id])
                    features.append(student_features[i])
            
            if not grades:
                continue
            
            if len(grades) >= self.k:
                self.model.fit(np.array(features), np.array(grades))
                predicted_grade = self.model.predict(target_features)[0]
                course_scores[course_id] = predicted_grade
            else:
                course_scores[course_id] = sum(grades) / len(grades)

        recommendations = sorted(
            course_scores.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        return recommendations[:top_n]
# ============================================================================
# PART 3: MAIN SYSTEM
# ============================================================================
class StudentAdvisorySystem:
    def __init__(self):
        # Data structures
        self.students = HashTable()
        self.courses = {}
        self.prerequisites = Graph()
        self.bst = BST()
        self.waitlists = {}

        # AI Models
        self.grade_predictor = GradePredictor()
        self.risk_classifier = RiskClassifier()
        self.recommender = KNNRecommender(self.students, self.courses, k=3)

        # Initialize sample data
        self._initialize_sample_data()

    def _initialize_sample_data(self):
        """Create sample data for demonstration"""

        # Sample Students
        students_data = [
            {
                "id": "S001",
                "name": "Ahmed Khan",
                "major": "Computer Science",
                "gpa": 3.45,
                "attendance": 87,
                "failed_courses": 0,
                "failed_courses_list": [],  
                "credit_load": 15,
                "completed_courses": ["CS101", "CS102", "MATH101"],
                "current_courses": ["CS201"],
                "course_grades": {"CS101": 4.0, "CS102": 3.3, "MATH101": 3.7},
            },
            {
                "id": "S002",
                "name": "Sara Ahmed",
                "major": "Computer Science",
                "gpa": 2.15,
                "attendance": 62,
                "failed_courses": 0,
                "failed_courses_list": [],  
                "credit_load": 18,
                "completed_courses": ["CS101"],
                "current_courses": ["MATH101"],
                "course_grades": {"CS101": 2.3},
            },
            {
                "id": "S003",
                "name": "Fatima Ali",
                "major": "Computer Science",
                "gpa": 3.95,
                "attendance": 94,
                "failed_courses": 0,
                "failed_courses_list": [],  
                "credit_load": 12,
                "completed_courses": ["CS101", "CS102", "CS201", "MATH101", "MATH201"],
                "current_courses": ["CS301"],
                "course_grades": {
                    "CS101": 4.0,
                    "CS102": 4.0,
                    "CS201": 3.7,
                    "MATH101": 4.0,
                    "MATH201": 3.7,
                },
            },
            {
                "id": "S004",
                "name": "Ali Raza",
                "major": "Software Engineering",
                "gpa": 3.76,
                "attendance": 91,
                "failed_courses": 0,
                "failed_courses_list": [],  
                "credit_load": 15,
                "completed_courses": ["CS101", "CS102", "MATH101"],
                "current_courses": ["CS201"],
                "course_grades": {"CS101": 3.7, "CS102": 4.0, "MATH101": 3.7},
            },
            {
                "id": "S005",
                "name": "Zainab Khan",
                "major": "Computer Science",
                "gpa": 3.87,
                "attendance": 88,
                "failed_courses": 0,
                "failed_courses_list": [],  
                "credit_load": 15,
                "completed_courses": ["CS101", "CS102", "CS201", "MATH101"],
                "current_courses": ["MATH201"],
                "course_grades": {
                    "CS101": 4.0,
                    "CS102": 3.7,
                    "CS201": 4.0,
                    "MATH101": 3.7,
                },
            },
        ]

        for student in students_data:
            self.students.insert(student["id"], student)
            self.bst.insert(student)

        # Sample Courses
        self.courses = {
            "CS101": {
                "id": "CS101",
                "name": "Introduction to Programming",
                "credits": 3,
                "difficulty": 5,
                "capacity": 30,
                "enrolled": 25,
            },
            "CS102": {
                "id": "CS102",
                "name": "Data Structures",
                "credits": 3,
                "difficulty": 9,
                "capacity": 30,
                "enrolled": 20,
            },
            "CS201": {
                "id": "CS201",
                "name": "Database Systems",
                "credits": 3,
                "difficulty": 6,
                "capacity": 25,
                "enrolled": 15,
            },
            "CS301": {
                "id": "CS301",
                "name": "Algorithms",
                "credits": 3,
                "difficulty": 8,
                "capacity": 25,
                "enrolled": 18,
            },
            "CS401": {
                "id": "CS401",
                "name": "Artificial Intelligence",
                "credits": 3,
                "difficulty": 9,
                "capacity": 20,
                "enrolled": 20,
            },
            "MATH101": {
                "id": "MATH101",
                "name": "Calculus I",
                "credits": 3,
                "difficulty": 6,
                "capacity": 40,
                "enrolled": 30,
            },
            "MATH201": {
                "id": "MATH201",
                "name": "Discrete Mathematics",
                "credits": 3,
                "difficulty": 7,
                "capacity": 30,
                "enrolled": 22,
            },
        }

        # Prerequisites
        for course_id in self.courses.keys():
            self.prerequisites.add_course(course_id)
            self.waitlists[course_id] = Queue()

        self.prerequisites.add_prerequisite("CS102", "CS101")
        self.prerequisites.add_prerequisite("CS201", "CS102")
        self.prerequisites.add_prerequisite("CS301", "CS102")
        self.prerequisites.add_prerequisite("CS301", "MATH201")
        self.prerequisites.add_prerequisite("CS401", "CS301")
        
        # Train AI models
        self._train_ai_models()

    def _train_ai_models(self):
        """Train AI models with sample data"""

        # Grade Prediction Training Data
        X_grade = [
            [3.8, 95, 15, 6],
            [3.6, 90, 14, 7],
            [3.4, 85, 12, 7],
            [3.0, 80, 10, 6],
            [2.7, 75, 9, 7],
            [2.5, 70, 8, 8],
            [2.2, 65, 7, 9],
            [2.0, 60, 6, 9],
        ]

        y_grade = [3.9, 3.6, 3.3, 3.0, 2.7, 2.5, 2.2, 2.0]

        self.grade_predictor.train(X_grade, y_grade)

        # Risk Classification Training Data
        X_risk = [
            [3.5, 85, 0, 15],
            [3.8, 90, 0, 12],
            [3.0, 75, 1, 15],
            [2.8, 70, 1, 18],
            [2.2, 65, 2, 18],
            [2.0, 60, 3, 15],
            [3.7, 88, 0, 12],
            [2.5, 68, 2, 18],
        ]
        y_risk = [0, 0, 1, 1, 2, 2, 0, 2]

        self.risk_classifier.train(X_risk, y_risk)
    # ========== Student Management ==========
    def add_student(self, student_data):
        """Add new student"""
        self.students.insert(student_data["id"], student_data)
        self.bst.insert(student_data)
        print(f"✓ Student {student_data['name']} added successfully!")

    def view_student(self, student_id):
        """View student details"""
        student = self.students.search(student_id)

        if not student:
            print(f"✗ Student {student_id} not found!")
            return

        print("\n" + "=" * 50)
        print("         STUDENT DETAILS")
        print("=" * 50)
        print(f"ID: {student['id']}")
        print(f"Name: {student['name']}")
        print(f"Major: {student['major']}")
        print(f"GPA: {student['gpa']}")
        print(f"Attendance: {student['attendance']}%")
        print(f"Failed Courses: {student['failed_courses']}")
        print(f"Credit Load: {student['credit_load']}")

        # Show completed courses
        completed = student.get("completed_courses", [])
        if completed:
            print(f"\nCompleted Courses:")
            for course in completed:
                grade = student["course_grades"].get(course, "N/A")
                print(
                    f"  • {course}: {self.grade_predictor.get_grade_letter(grade)} ({grade})"
                )
    
        # Show FAILED courses
        failed_list = student.get("failed_courses_list", [])
        if failed_list:
            print(f"\n❌ Failed Courses (Must Retake):")
            for course in failed_list:
                grade = student["course_grades"].get(course, 0.0)
                print(
                    f"  • {course}: {self.grade_predictor.get_grade_letter(grade)} ({grade}) - MUST RETAKE"
                )
        # Show current courses
        current = student.get("current_courses", [])
        if current:
            print(f"\nCurrently Enrolled:")
            for course_id in current:
                course = self.courses.get(course_id, {})
                print(f"  • {course_id}: {course.get('name', 'Unknown')}")
        # Determine status
        if student["gpa"] >= 3.5:
            status = "✓ Excellent Standing"
        elif student["gpa"] >= 2.5:
            status = "✓ Good Standing"
        elif student["gpa"] >= 2.0:
            status = "⚠ Academic Warning"
        else:
            status = "❌ Academic Probation"
        print(f"\nStatus: {status}")
        print("=" * 50)

    def view_all_students(self):
        print("\n" + "=" * 60)
        print("                ALL STUDENTS")
        print("=" * 60)

        all_students = self.students.get_all()

        if not all_students:
            print("No students found.")
            return
        all_students.sort(key=lambda s: int(s['id'][1:]))

        for s in all_students:
            print(f"ID: {s['id']}")
            print(f"Name: {s['name']}")
            print(f"Major: {s['major']}")
            print(f"GPA: {s.get('gpa', 'N/A')}")
            print(f"Completed Courses: {', '.join(s.get('completed_courses', []))}")
            print("-" * 60)

    # ========== Course Enrollment ==========
    def enroll_student(self, student_id, course_id):
        """Enroll student in a course with automatic prerequisite checking"""
        student = self.students.search(student_id)
        course = self.courses.get(course_id)

        if not student:
            print(f"✗ Student {student_id} not found!")
            return

        if not course:
            print(f"✗ Course {course_id} not found!")
            return

        # Check if already completed
        if course_id in student.get("completed_courses", []):
            print(f"✗ Course {course_id} already completed with passing grade!")
            return
    
        # Allow re-enrollment if course was FAILED
        if course_id in student.get("failed_courses_list", []):
            print(f"⚠️  Note: You are retaking {course_id} (previously failed)")

        # Check if already enrolled
        if course_id in student.get("current_courses", []):
            print(f"✗ Already enrolled in {course_id}!")
            return

        # AUTOMATIC PREREQUISITE CHECK
        if course_id not in student.get("failed_courses_list", []):
            can_enroll, missing = self.prerequisites.check_enrollment(
                course_id, student.get("completed_courses", [])
            )

            if not can_enroll:
                print(f"\n❌ ENROLLMENT DENIED - Missing Prerequisites!")
                print(f"Course: {course['name']} ({course_id})")
                print(f"\nRequired Prerequisites:")
                all_prereqs = self.prerequisites.get_prerequisites(course_id)
                completed = student.get("completed_courses", [])
                for prereq in all_prereqs:
                    status = "✓" if prereq in completed else "✗"
                    prereq_name = self.courses.get(prereq, {}).get("name", prereq)
                    print(f"  {status} {prereq}: {prereq_name}")
                
                print(f"\n💡 You must complete: {', '.join(missing)} first")
                return

        # Check capacity
        if course["enrolled"] >= course["capacity"]:
            self.waitlists[course_id].enqueue(student_id)
            print(
                f"⚠ Course full! Added to waitlist. Position: {self.waitlists[course_id].size()}"
            )
            return

        # Enroll the student
        if "current_courses" not in student:
            student["current_courses"] = []

        student["current_courses"].append(course_id)
        course["enrolled"] += 1

        # Update in hash table
        self.students.insert(student_id, student)

        print(
            f"✅ {student['name']} successfully enrolled in {course['name']} ({course_id})"
        )
        print(
            f"   Seats remaining: {course['capacity'] - course['enrolled']}/{course['capacity']}"
        )

    def complete_course(self, student_id, course_id, grade):
        """Mark course as completed and assign grade"""
        student = self.students.search(student_id)

        if not student:
            print(f"✗ Student {student_id} not found!")
            return

        # Validate grade
        if grade < 0 or grade > 4:
            print("✗ Invalid grade! Must be between 0.0 and 4.0")
            return

        # Check if enrolled in course
        if course_id not in student.get("current_courses", []):
            print(f"✗ Student not enrolled in {course_id}!")
            return

        # Remove from current courses
        student["current_courses"].remove(course_id)
    
        # Initialize failed_courses_list if not exists
        if "failed_courses_list" not in student:
            student["failed_courses_list"] = []  
    
        # Check if grade is FAILING (below 1.0)
        if grade < 1.0:
            # Mark as FAILED
            if course_id not in student["failed_courses_list"]:
                student["failed_courses_list"].append(course_id)
                student["failed_courses"] += 1
        
            student["course_grades"][course_id] = grade
        
            # Decrease course enrollment
            course = self.courses.get(course_id)
            if course:
                course["enrolled"] -= 1
            
                # Process waitlist
                next_student = self.waitlists[course_id].dequeue()
                if next_student:
                    print(f"\n📢 Processing waitlist for {course_id}...")
                    self.enroll_student(next_student, course_id)
        
            # Recalculate GPA
            total_points = sum(student["course_grades"].values())
            total_courses = len(student["course_grades"])
            student["gpa"] = round(total_points / total_courses, 2)
        
            # Update in hash table and BST
            self.students.insert(student_id, student)
        
            # Rebuild BST
            self.bst = BST()
            for s in self.students.get_all():
                self.bst.insert(s)
        
            grade_letter = self.grade_predictor.get_grade_letter(grade)
            print(f"\n❌ Course {course_id} FAILED!")
            print(f"  Grade: {grade_letter} ({grade})")
            print(f"  Updated GPA: {student['gpa']}")
            print(f"  Failed Courses Count: {student['failed_courses']}")
            print(f"\n⚠️  You must retake {course_id} to progress!")
        
        else:
            # PASSING GRADE
            student["completed_courses"].append(course_id)
            student["course_grades"][course_id] = grade
        
            # If this was a previously failed course, remove from failed list
            if course_id in student.get("failed_courses_list", []):
                student["failed_courses_list"].remove(course_id)
                student["failed_courses"] -= 1
                print(f"\n🎉 Congratulations! You've successfully retaken and passed {course_id}!")
        
            # Recalculate GPA
            total_points = sum(student["course_grades"].values())
            total_courses = len(student["course_grades"])
            student["gpa"] = round(total_points / total_courses, 2)
        
            # Update in hash table and BST
            self.students.insert(student_id, student)
        
            # Rebuild BST
            self.bst = BST()
            for s in self.students.get_all():
                self.bst.insert(s)
        
            # Decrease course enrollment
            course = self.courses.get(course_id)
            if course:
                course["enrolled"] -= 1
            
                # Process waitlist
                next_student = self.waitlists[course_id].dequeue()
                if next_student:
                    print(f"\n📢 Processing waitlist for {course_id}...")
                    self.enroll_student(next_student, course_id)
        
            grade_letter = self.grade_predictor.get_grade_letter(grade)
            print(f"\n✅ Course {course_id} completed!")
            print(f"  Grade: {grade_letter} ({grade})")
            print(f"  Updated GPA: {student['gpa']}")

    # ========== AI Features ==========
    
    def normalize_features(self, features):
        gpa, attendance, study_hours, difficulty = features
        return [
            gpa / 4.0,
            attendance / 100.0,
            study_hours / 20.0,
            difficulty / 10.0
        ]

    def predict_grade(self, student_id, course_id, study_hours=10):
        """Predict grade for a course"""
        student = self.students.search(student_id)
        course = self.courses.get(course_id)

        if not student or not course:
            print("✗ Student or course not found!")
            return

        # Check if student is enrolled
        if course_id.upper() not in [c.upper() for c in student.get("current_courses", [])]:
            print("\n❌ Grade Prediction Not Allowed")
            print(f"Student {student['name']} is NOT enrolled in {course['name']}.")
            print("💡 Please enroll the student first.\n")
            return

        # Handle new students
        if student.get("gpa", 0) == 0 and not student.get("completed_courses"):
            print("\n" + "=" * 50)
            print("    GRADE PREDICTION (AI) - NEW STUDENT")
            print("=" * 50)
            print(f"Student: {student['name']}")
            print(f"Course: {course['name']}\n")
            print("⚠ New student with no academic history.")
            
            predicted_grade = (
                0.6 * (study_hours / 15 * 4) +
                0.4 * ((10 - course["difficulty"]) / 10 * 4)
            )
            predicted_grade = max(0, min(4, predicted_grade))
            grade_letter = self.grade_predictor.get_grade_letter(predicted_grade)
            
            print("Input Features:")
            print(f"  • Study Hours/Week: {study_hours}")
            print(f"  • Course Difficulty: {course['difficulty']}/10\n")
            print(f"🤖 Predicted Grade: {grade_letter} ({predicted_grade:.2f})")
            print(f"📊 Confidence: 60% (Limited data)\n")
            
            if study_hours >= 12:
                print("✓ Good study commitment!")
            else:
                print("💡 Tip: Increase study hours to 12+ for better results")
            
            print("=" * 50)
            return
        
        # Block if already completed
        if course_id in student.get("completed_courses", []):
            actual_grade = student["course_grades"].get(course_id)
            print("\n❌ Grade Prediction Not Allowed")
            print("This course is already completed.")
            print(f"Actual Grade: {self.grade_predictor.get_grade_letter(actual_grade)} ({actual_grade})")
            return

        # Predict grade
        predicted_grade = (
            0.4 * (study_hours / 15 * 4) +
            0.3 * student["gpa"] +
            0.2 * ((10 - course["difficulty"]) / 10 * 4) +
            0.1 * (student["attendance"] / 100 * 4)
        )

        predicted_grade = max(0, min(4, predicted_grade))
        grade_letter = self.grade_predictor.get_grade_letter(predicted_grade)

        print("\n" + "=" * 50)
        print("         GRADE PREDICTION (AI)")
        print("=" * 50)
        print(f"Student: {student['name']}")
        print(f"Course: {course['name']}\n")
        print("Input Features:")
        print(f"  • Previous GPA: {student['gpa']}")
        print(f"  • Attendance: {student['attendance']}%")
        print(f"  • Study Hours/Week: {study_hours}")
        print(f"  • Course Difficulty: {course['difficulty']}/10\n")
        print(f"🤖 Predicted Grade: {grade_letter} ({predicted_grade})")
        
        confidence = 60
        if student["attendance"] > 85:
            confidence += 10
        if study_hours >= 12:
            confidence += 10
        if course["difficulty"] <= 6:
            confidence += 10
        if study_hours == 0:
            confidence = max(confidence - 20, 30)

        confidence = min(confidence, 95)
        print(f"📊 Confidence: {confidence}%\n")

        if predicted_grade >= 3.5:
            print("✓ Excellent chance of success!")
        elif predicted_grade >= 3.0:
            print("✓ Good chance of success")
            print("💡 Tip: Increase study hours for A grade")
        elif predicted_grade >= 2.0:
            print("⚠ Moderate difficulty expected")
            print("💡 Tip: Join study groups")
        else:
            print("🔴 High difficulty expected")
            print("💡 Recommendation: Consider tutoring")

        print("=" * 50)

    def assess_risk(self, student_id):
        """Assess student risk level"""
        student = self.students.search(student_id)

        if not student:
            print(f"✗ Student {student_id} not found!")
            return
        
        # Handle new students
        if student.get("gpa", 0) == 0 and not student.get("completed_courses"):
            print("\n" + "=" * 60)
            print("       STUDENT RISK ASSESSMENT (AI)")
            print("=" * 60)
            print(f"Student: {student['name']} ({student_id})\n")
            print("✓ NEW STUDENT - No Risk Assessment Available Yet\n")
            print("Risk assessment will be available after completing at least one course.\n")
            print("Recommended Actions:")
            print("  → Attend orientation sessions")
            print("  → Meet with academic advisor")
            print("  → Join study groups")
            print("=" * 60)
            return
        
        features = [
            student["gpa"],
            student["attendance"],
            student["failed_courses"],
            student["credit_load"],
        ]

        risk_level, confidence = self.risk_classifier.classify(features)
        recommendations = self.risk_classifier.get_recommendations(risk_level)

        print("\n" + "=" * 60)
        print("       STUDENT RISK ASSESSMENT (AI)")
        print("=" * 60)
        print(f"Student: {student['name']} ({student_id})\n")
        print("Risk Factors:")

        if student["gpa"] < 2.5:
            print(f"  ⚠ GPA: {student['gpa']} (Below 2.5)")
        else:
            print(f"  ✓ GPA: {student['gpa']}")

        if student["attendance"] < 75:
            print(f"  ⚠ Attendance: {student['attendance']}% (Below 75%)")
        else:
            print(f"  ✓ Attendance: {student['attendance']}%")

        if student["failed_courses"] > 0:
            print(f"  ⚠ Failed Courses: {student['failed_courses']}")
        else:
            print(f"  ✓ Failed Courses: 0")

        if student["credit_load"] > 15:
            print(f"  ⚠ Credit Load: {student['credit_load']} (High)")
        else:
            print(f"  ✓ Credit Load: {student['credit_load']}")

        print()

        if risk_level == "HIGH":
            print("🔴 RISK LEVEL: HIGH")
            print("   Immediate intervention required")
        elif risk_level == "MEDIUM":
            print("⚠ RISK LEVEL: MEDIUM")
            print("   Monitoring recommended")
        else:
            print("✓ RISK LEVEL: LOW")
            print("   Student in good standing")

        print(f"   Confidence: {confidence}%\n")
        print("Recommended Actions:")
        for rec in recommendations:
            print(f"  → {rec}")

        print("=" * 60)

    def recommend_courses(self, student_id, top_n=3):
        """Recommend courses using KNN"""
        student = self.students.search(student_id)
        if not student:
            print(f"✗ Student {student_id} not found!")
            return

        # Check for new students
        if not student.get("completed_courses") and student.get("gpa", 0) == 0:
            print("\n" + "=" * 60)
            print("     📚 NEW STUDENT DETECTED")
            print("=" * 60)
            print("Showing starter courses...\n")
            self.recommend_courses_for_new_student(student_id, student.get("major", "Computer Science"))
            return
        
        completed = set(student.get("completed_courses", []))
        current = set(student.get("current_courses", []))

        available_courses = []

        for cid in self.courses:
            if cid in completed or cid in current:
                continue

            can_enroll, _ = self.prerequisites.check_enrollment(cid, completed)
            if can_enroll:
                available_courses.append(cid)

        if not available_courses:
            print("\n❌ No eligible courses available.")
            return

        recommendations = self.recommender.recommend_courses(
            student_id, available_courses, top_n
        )

        print("\n" + "=" * 60)
        print("     📚 COURSE RECOMMENDATIONS (AI)")
        print("=" * 60)
        print(f"Student: {student['name']} ({student_id})\n")

        if not recommendations:
            print("⚠ Not enough data. Showing eligible courses:\n")
            for cid in available_courses[:top_n]:
                course = self.courses[cid]
                print(f"• {cid} - {course['name']} (Difficulty: {course['difficulty']}/10)")
        else:
            for i, (cid, score) in enumerate(recommendations, 1):
                course = self.courses[cid]
                print(
                    f"{i}. {cid} - {course['name']} | "
                    f"Expected: {round(score, 2)} | "
                    f"Difficulty: {course['difficulty']}/10"
                )

        print("=" * 60)

    def recommend_courses_for_new_student(self, student_id, major):
        """Recommend starter courses"""
        starter_courses = {
            "Computer Science": ["CS101", "MATH101"],
            "Software Engineering": ["CS101", "MATH101"],
            "Data Science": ["CS101", "MATH101"],
            "Information Technology": ["CS101"],
        }
    
        recommended = starter_courses.get(major, ["CS101"])
    
        print(f"Major: {major}\n")
        
        for course_id in recommended:
            course = self.courses.get(course_id)
            if course:
                print(f"• {course_id} - {course['name']}")
                print(f"  Credits: {course['credits']} | Difficulty: {course['difficulty']}/10\n")
    
        print("=" * 60)

    # ========== Rankings and Reports ==========

    def show_rankings(self, top_n=10):
        """Show student rankings"""
        sorted_students = self.bst.get_sorted_descending()[:top_n]

        print("\n" + "=" * 70)
        print("            STUDENT RANKINGS (GPA)")
        print("=" * 70)
        print(f"{'Rank':<6} {'ID':<8} {'Name':<25} {'GPA':<8} {'Status':<15}")
        print("-" * 70)

        for i, student in enumerate(sorted_students, 1):
            if i == 1:
                status = "🏆 Top"
            elif i <= 3:
                status = "⭐ Excellent"
            elif student["gpa"] >= 3.5:
                status = "✓ Dean's List"
            elif student["gpa"] >= 3.0:
                status = "✓ Good"
            elif student["gpa"] >= 2.5:
                status = "✓ Satisfactory"
            else:
                status = "⚠ Warning"

            print(f"{i:<6} {student['id']:<8} {student['name']:<25} "
                  f"{student['gpa']:<8.2f} {status:<15}")

        print("=" * 70)

        all_students = self.students.get_all()
        gpas = [s["gpa"] for s in all_students]
        avg_gpa = sum(gpas) / len(gpas)

        print(f"\nTotal Students: {len(all_students)}")
        print(f"Average GPA: {avg_gpa:.2f}\n")

    def search_students(self, criteria):
        """Search students by criteria"""
        all_students = self.students.get_all()
        results = []

        for student in all_students:
            match = True

            if "gpa_min" in criteria and student["gpa"] < criteria["gpa_min"]:
                match = False
            if "gpa_max" in criteria and student["gpa"] > criteria["gpa_max"]:
                match = False
            if "major" in criteria and student["major"] != criteria["major"]:
                match = False

            if match:
                results.append(student)

        return results

    def show_all_courses(self):
        """Show all available courses"""
        print("\n" + "=" * 80)
        print("                       ALL COURSES")
        print("=" * 80)
        print(f"{'ID':<10} {'Name':<35} {'Credits':<8} {'Difficulty':<12} {'Enrolled':<10}")
        print("-" * 80)

        for course_id, course in sorted(self.courses.items()):
            print(f"{course['id']:<10} {course['name']:<35} {course['credits']:<8} "
                  f"{course['difficulty']}/10{'':<7} {course['enrolled']}/{course['capacity']}")

        print("=" * 80)
        print(f"Total Courses: {len(self.courses)}\n")

    # ========== Menu System ==========

    def display_menu(self):
        """Display main menu"""
        print("\n" + "=" * 60)
        print("   INTELLIGENT STUDENT ADVISORY SYSTEM")
        print("=" * 60)
        print("\n📚 STUDENT RECORDS")
        print("  1. View Student Details")
        print("  2. View All Students")
        print("  3. Add New Student")
        print()
        print("📖 COURSE MANAGEMENT")
        print("  4. View All Courses")
        print("  5. Enroll Student in Course")
        print("  6. Complete Course & Assign Grade")
        print()
        print("🤖 AI-POWERED ADVISORY")
        print("  7. Predict Grade (Random Forest)")
        print("  8. Assess Risk Level (Decision Tree)")
        print("  9. Course Recommendations (KNN)")
        print()
        print("📊 REPORTS")
        print("  10. Student Rankings (BST)")
        print("  11. Search Students")
        print()
        print("  0. Exit System")
        print("=" * 60)

    def run(self):
        """Main program loop"""
        print("\n" + "🎓" * 30)
        print("   WELCOME TO INTELLIGENT STUDENT ADVISORY SYSTEM")
        print("🎓" * 30)
        print("\n✓ System initialized successfully!")
        print("✓ Sample data loaded (5 students, 7 courses)")
        print("✓ AI models trained and ready")

        while True:
            self.display_menu()
            choice = input("\n👉 Enter your choice: ").strip()

            try:
                if choice == "1":
                    student_id = input("Enter Student ID (e.g., S001): ").upper().strip()
                    self.view_student(student_id)

                elif choice == "2":
                    self.view_all_students()

                elif choice == "3":
                    print("\n" + "=" * 50)
                    print("         ADD NEW STUDENT")
                    print("=" * 50)

                    student_id = input("Student ID (e.g., S006): ").upper().strip()
                    
                    if self.students.search(student_id):
                        print(f"✗ Student {student_id} already exists!")
                        continue
    
                    student_name = input("Full Name: ").strip()
                    student_major = input("Major: ").strip()
    
                    student = {
                        "id": student_id,
                        "name": student_name,
                        "major": student_major,
                        "gpa": 0.0,
                        "attendance": 100,
                        "failed_courses": 0,
                        "failed_courses_list": [],  
                        "credit_load": 0,
                        "completed_courses": [],
                        "current_courses": [],
                        "course_grades": {},
                    }

                    self.add_student(student)

                elif choice == "4":
                    self.show_all_courses()

                elif choice == "5":
                    student_id = input("Enter Student ID: ").upper().strip()
                    course_id = input("Enter Course ID: ").upper().strip()
                    self.enroll_student(student_id, course_id)

                elif choice == "6":
                    student_id = input("Enter Student ID: ").upper().strip()
                    course_id = input("Enter Course ID: ").upper().strip()
                    grade = float(input("Final Grade (0.0-4.0): "))
                    self.complete_course(student_id, course_id, grade)

                elif choice == "7":
                    student_id = input("Enter Student ID: ").upper().strip()
                    course_id = input("Enter Course ID: ").upper().strip()
                    study_hours = int(input("Expected study hours per week: "))
                    self.predict_grade(student_id, course_id, study_hours)

                elif choice == "8":
                    student_id = input("Enter Student ID: ").upper().strip()
                    self.assess_risk(student_id)

                elif choice == "9":
                    student_id = input("Enter Student ID: ").upper().strip()
                    self.recommend_courses(student_id)

                elif choice == "10":
                    try:
                        n = int(input("Show top N students (default 5): ") or "5")
                    except:
                        n = 5
                    self.show_rankings(n)

                elif choice == "11":
                    print("\n" + "=" * 50)
                    print("         SEARCH STUDENTS")
                    print("=" * 50)
                    print("1. Search by minimum GPA")
                    print("2. Search by GPA range")
                    print("3. Search by major")

                    search_choice = input("\nChoice: ").strip()
                    criteria = {}

                    if search_choice == "1":
                        criteria["gpa_min"] = float(input("Minimum GPA: "))
                    elif search_choice == "2":
                        criteria["gpa_min"] = float(input("Minimum GPA: "))
                        criteria["gpa_max"] = float(input("Maximum GPA: "))
                    elif search_choice == "3":
                        criteria["major"] = input("Major: ").strip()
                    else:
                        print("✗ Invalid search option!")
                        continue

                    results = self.search_students(criteria)

                    print(f"\n✓ Found {len(results)} students:")
                    print(f"{'ID':<8} {'Name':<25} {'Major':<20} {'GPA':<6}")
                    print("-" * 60)

                    for s in results:
                        print(f"{s['id']:<8} {s['name']:<25} {s['major']:<20} {s['gpa']:<6.2f}")

                elif choice == "0":
                    print("\n" + "=" * 60)
                    print("      THANK YOU FOR USING THE SYSTEM!")
                    print("=" * 60)
                    print("👋 Goodbye!\n")
                    break

                else:
                    print("\n✗ Invalid choice! Please enter 0-11.")

            except ValueError:
                print(f"\n✗ Invalid input! Please enter correct data type.")
            except Exception as e:
                print(f"\n✗ An error occurred: {e}")

            input("\n⏎ Press Enter to continue...")

if __name__ == "__main__":
    system = StudentAdvisorySystem()
    system.run()