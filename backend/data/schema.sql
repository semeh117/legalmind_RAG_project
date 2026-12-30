-- HR database of NexTech Analytics Corp. (fictional company of the sample contract).
-- Dates are ISO text (YYYY-MM-DD), money is in USD per year.
PRAGMA foreign_keys = ON;

CREATE TABLE departments (
    id            INTEGER PRIMARY KEY,
    name          TEXT    NOT NULL UNIQUE,
    location      TEXT    NOT NULL,
    annual_budget INTEGER NOT NULL CHECK (annual_budget > 0)
);

CREATE TABLE employees (
    id                    INTEGER PRIMARY KEY,
    full_name             TEXT    NOT NULL UNIQUE,
    birth_date            TEXT    NOT NULL,
    job_title             TEXT    NOT NULL,
    department_id         INTEGER NOT NULL REFERENCES departments(id),
    manager_id            INTEGER REFERENCES employees(id),   -- NULL for department heads
    hire_date             TEXT    NOT NULL,
    base_salary           INTEGER NOT NULL CHECK (base_salary > 0),
    work_mode             TEXT    NOT NULL CHECK (work_mode IN ('remote', 'hybrid', 'on-site')),
    office_days_per_month INTEGER NOT NULL CHECK (office_days_per_month BETWEEN 0 AND 23),
    status                TEXT    NOT NULL CHECK (status IN ('active', 'terminated'))
);

CREATE TABLE leave_requests (
    id           INTEGER PRIMARY KEY,
    employee_id  INTEGER NOT NULL REFERENCES employees(id),
    leave_type   TEXT    NOT NULL CHECK (leave_type IN ('PTO', 'sick', 'parental')),
    start_date   TEXT    NOT NULL,
    end_date     TEXT    NOT NULL,
    working_days INTEGER NOT NULL CHECK (working_days > 0),  -- Monday to Friday, both ends included
    status       TEXT    NOT NULL CHECK (status IN ('approved', 'pending', 'rejected')),
    CHECK (end_date >= start_date)
);

CREATE INDEX idx_employees_department ON employees(department_id);
CREATE INDEX idx_leave_employee ON leave_requests(employee_id);
