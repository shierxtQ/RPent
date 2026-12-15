; RoboCasa365 kitchen domain of the HSP-Plan baseline (predefined; the high-level planner writes only the problem).
; A place is a fixture or region the mobile base can drive to (counter, sink, stove, cabinet, drawer, fridge,
; microwave, dishwasher, toaster, coffee machine, ...). An item is a movable object; an item can also hold
; other items (bowl, pan, plate, cup, tupperware, basket, colander, cutting board). A skill names a manipulation
; process (stir, scrub, wash, rinse, pour, ...).
(define (domain robocasa-kitchen)
  (:requirements :strips :typing :negative-preconditions)
  (:types item place - target
          skill)
  (:predicates
    (robot-at ?p - place)                 ; the base is in front of place ?p
    (hand-empty)                          ; the gripper holds nothing
    (holding ?i - item)                   ; the gripper holds item ?i
    (at ?i - item ?p - place)             ; item ?i is on or inside place ?p
    (in ?i - item ?c - item)              ; item ?i is inside or on item ?c
    (openable ?p - place)                 ; ?p has a door, lid, drawer, head or rack that opens
    (closed ?p - place)                   ; that door, lid, drawer, head or rack is closed (pushed in)
    (switchable ?p - place)               ; ?p can be switched on and off (burner, faucet, button, appliance)
    (switched-on ?p - place)              ; ?p is on
    (done ?s - skill ?x - target))        ; skill ?s has been applied to ?x

  (:action navigate
    :parameters (?from - place ?to - place)
    :precondition (and (robot-at ?from))
    :effect (and (robot-at ?to) (not (robot-at ?from))))

  (:action pick
    :parameters (?i - item ?p - place)
    :precondition (and (robot-at ?p) (hand-empty) (at ?i ?p) (not (closed ?p)))
    :effect (and (holding ?i) (not (hand-empty)) (not (at ?i ?p))))

  (:action place
    :parameters (?i - item ?p - place)
    :precondition (and (robot-at ?p) (holding ?i) (not (closed ?p)))
    :effect (and (at ?i ?p) (hand-empty) (not (holding ?i))))

  (:action pick-from
    :parameters (?i - item ?c - item ?p - place)
    :precondition (and (robot-at ?p) (hand-empty) (in ?i ?c) (at ?c ?p) (not (closed ?p)))
    :effect (and (holding ?i) (not (hand-empty)) (not (in ?i ?c))))

  (:action place-in
    :parameters (?i - item ?c - item ?p - place)
    :precondition (and (robot-at ?p) (holding ?i) (at ?c ?p) (not (closed ?p)))
    :effect (and (in ?i ?c) (hand-empty) (not (holding ?i))))

  (:action open
    :parameters (?p - place)
    :precondition (and (robot-at ?p) (hand-empty) (openable ?p) (closed ?p))
    :effect (and (not (closed ?p))))

  (:action close
    :parameters (?p - place)
    :precondition (and (robot-at ?p) (hand-empty) (openable ?p) (not (closed ?p)))
    :effect (and (closed ?p)))

  (:action turn-on
    :parameters (?p - place)
    :precondition (and (robot-at ?p) (hand-empty) (switchable ?p) (not (switched-on ?p)))
    :effect (and (switched-on ?p)))

  (:action turn-off
    :parameters (?p - place)
    :precondition (and (robot-at ?p) (hand-empty) (switchable ?p) (switched-on ?p))
    :effect (and (not (switched-on ?p))))

  (:action apply-skill
    :parameters (?s - skill ?x - target ?p - place)
    :precondition (and (robot-at ?p) (hand-empty))
    :effect (and (done ?s ?x)))

  (:action apply-skill-with
    :parameters (?s - skill ?tool - item ?x - target ?p - place)
    :precondition (and (robot-at ?p) (holding ?tool))
    :effect (and (done ?s ?x)))

  (:action apply-skill-held
    :parameters (?s - skill ?i - item ?p - place)
    :precondition (and (robot-at ?p) (holding ?i))
    :effect (and (done ?s ?i))))
