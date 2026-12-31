import Fourier.BooleanExchange

/-!
# In-place switches for a gathered payload bank

The control wires belong to the immutable name computation. The switches
act only on the separate payload bank. A record of `r` bits costs `17*r`
Clifford+T gates per comparator. In particular, no copy of the incoming
payload is retained for the return trip.
-/

namespace Fourier.Staircase.Routing
open CliffordT CliffordT.Reversible CliffordT.Boolean.Arithmetic

variable {n m r : ℕ}

def bitSwitch (c a b : Fin n) (ca : c ≠ a) (cb : c ≠ b) (ab : a ≠ b) :
    List (Reversible n) :=
  [.cx a b ab, .ccx c b a cb ca ab.symm, .cx a b ab]

theorem bitSwitch_eval (c a b : Fin n) (ca : c ≠ a) (cb : c ≠ b) (ab : a ≠ b)
    (x : Bits n) (j : Fin n) :
    execute (bitSwitch c a b ca cb ab) x j =
      if x c then x (Equiv.swap a b j) else x j := by
  by_cases ha : j = a
  · subst j
    cases hx : x c <;> cases hy : x a <;> cases hz : x b <;>
      simp [bitSwitch,update,controlledFlip,doubleFlip,cb,ab,hx,hy,hz]
  by_cases hb : j = b
  · subst j
    cases hx : x c <;> cases hy : x a <;> cases hz : x b <;>
      simp [bitSwitch,update,controlledFlip,doubleFlip,cb,ab,ab.symm,hx,hy,hz]
  simp only [bitSwitch,execute_cons,execute_nil,cx_other _ hb,
    update_other (.ccx c b a cb ca ab.symm) _ j ha,
    Equiv.swap_apply_of_ne_of_ne ha hb,ite_self]

/-- Wires used by a bank of `m` words immediately after `n` control bits. -/
def port (n : ℕ) (i : Fin m) (b : Fin r) : Fin (n+m*r) :=
  Fin.natAdd n (finProdFinEquiv (i,b))

theorem port_inj {i j : Fin m} {b d : Fin r} :
    port n i b = port n j d ↔ i = j ∧ b = d := by simp [port]

theorem port_separate (c : Fin n) (i : Fin m) (b : Fin r) :
    c.castAdd (m*r) ≠ port n i b := by
  simp only [ne_eq,Fin.ext_iff,Fin.val_castAdd,port,Fin.val_natAdd]
  omega

def pack (m : ℕ) (y : ℕ → Bits r) : Bits (m*r) := fun j =>
  let p := finProdFinEquiv.symm j
  y p.1 p.2

def bank (m : ℕ) (x : Bits n) (y : ℕ → Bits r) : Bits (n+m*r) :=
  Fin.append x (pack m y)

@[simp] theorem bank_control (x : Bits n) (y : ℕ → Bits r) (c : Fin n) :
    bank m x y (c.castAdd (m*r)) = x c := by simp [bank]

@[simp] theorem bank_payload (x : Bits n) (y : ℕ → Bits r) (i : Fin m) (b : Fin r) :
    bank m x y (port n i b) = y i.val b := by simp [bank,port,pack]

def one (c : Fin n) (i j : Fin m) (h : i ≠ j) (b : Fin r) : List (Reversible (n+m*r)) :=
  bitSwitch (c.castAdd (m*r)) (port n i b) (port n j b)
    (port_separate _ _ _) (port_separate _ _ _) (fun e => h (port_inj.mp e).1)

private theorem one_control (c : Fin n) (i j : Fin m) (h : i ≠ j) (b : Fin r)
    (w : Bits (n+m*r)) (t : Fin n) :
    execute (one c i j h b) w (t.castAdd (m*r)) = w (t.castAdd (m*r)) := by
  rw [one,bitSwitch_eval,Equiv.swap_apply_of_ne_of_ne (port_separate _ _ _)
    (port_separate _ _ _),ite_self]

private theorem port_swap (i j a : Fin m) (b : Fin r) :
    Equiv.swap (port n i b) (port n j b) (port n a b) =
      port n (Equiv.swap i j a) b := by
  by_cases ha : a = i
  · subst a; simp
  by_cases hb : a = j
  · subst a; simp
  rw [Equiv.swap_apply_of_ne_of_ne ha hb,
    Equiv.swap_apply_of_ne_of_ne (fun h => ha (port_inj.mp h).1)
      (fun h => hb (port_inj.mp h).1)]

private theorem one_payload (c : Fin n) (i j : Fin m) (h : i ≠ j) (b : Fin r)
    (w : Bits (n+m*r)) (a : Fin m) (d : Fin r) :
    execute (one c i j h b) w (port n a d) =
      if w (c.castAdd (m*r)) = true ∧ d = b then w (port n (Equiv.swap i j a) d)
      else w (port n a d) := by
  rw [one,bitSwitch_eval]
  by_cases he : d = b
  · subst d; simp only [port_swap,and_true]
  · rw [Equiv.swap_apply_of_ne_of_ne (fun h => he (port_inj.mp h).2)
      (fun h => he (port_inj.mp h).2)]
    simp [he]

private theorem many_control (c : Fin n) (i j : Fin m) (h : i ≠ j) (bs : List (Fin r))
    (w : Bits (n+m*r)) (t : Fin n) :
    execute (bs.flatMap (one c i j h)) w (t.castAdd (m*r)) = w (t.castAdd (m*r)) := by
  induction bs generalizing w with
  | nil => rfl
  | cons b bs ih => rw [List.flatMap_cons,execute_append,ih,one_control]

private theorem many_payload (c : Fin n) (i j : Fin m) (h : i ≠ j) (bs : List (Fin r))
    (nd : bs.Nodup) (w : Bits (n+m*r)) (a : Fin m) (d : Fin r) :
    execute (bs.flatMap (one c i j h)) w (port n a d) =
      if w (c.castAdd (m*r)) = true ∧ d ∈ bs then w (port n (Equiv.swap i j a) d)
      else w (port n a d) := by
  induction bs generalizing w with
  | nil => simp
  | cons b bs ih =>
    obtain ⟨hb,ht⟩ := List.nodup_cons.mp nd
    rw [List.flatMap_cons,execute_append,ih ht,one_control,one_payload,one_payload]
    by_cases he : d = b
    · subst d; simp [hb]
    · simp [he]

def record (r : ℕ) (c : Fin n) (i j : Fin m) (h : i ≠ j) :
    List (Reversible (n+m*r)) :=
  (List.finRange r).flatMap (one c i j h)

theorem record_cost (r : ℕ) (c : Fin n) (i j : Fin m) (h : i ≠ j) :
    bill (record r c i j h) = 17*r := by
  have aux (bs : List (Fin r)) : bill (bs.flatMap (one c i j h)) = 17*bs.length := by
    induction bs with
    | nil => rfl
    | cons b bs ih =>
      rw [List.flatMap_cons,bill_append,ih,List.length_cons,Nat.mul_succ,
        show bill (one c i j h b) = 17 by rfl, Nat.add_comm]
  simpa [record] using aux (List.finRange r)

private theorem swap_val (i j a : Fin m) :
    (Equiv.swap i j a).val = Equiv.swap i.val j.val a.val := by
  by_cases hi : a = i
  · subst a; simp
  by_cases hj : a = j
  · subst a; simp
  rw [Equiv.swap_apply_of_ne_of_ne hi hj,
    Equiv.swap_apply_of_ne_of_ne (fun h => hi (Fin.ext h)) (fun h => hj (Fin.ext h))]

theorem record_eval (c : Fin n) (i j : Fin m) (h : i ≠ j) (x : Bits n)
    (y : ℕ → Bits r) :
    execute (record r c i j h) (bank m x y) =
      bank m x (y ∘ Frame.toggle i.val j.val (x c)) := by
  funext a
  cases a using Fin.addCases with
  | left t => rw [record,many_control,bank_control,bank_control]
  | right t =>
    obtain ⟨⟨a,b⟩,rfl⟩ := finProdFinEquiv.surjective t
    change execute (record r c i j h) (bank m x y) (port n a b) =
      bank m x (y ∘ Frame.toggle i.val j.val (x c)) (port n a b)
    rw [record,many_payload _ _ _ _ _ (List.nodup_finRange _),bank_control,
      bank_payload,bank_payload,bank_payload]
    cases hx : x c <;> simp [Frame.toggle,swap_val]

end Fourier.Staircase.Routing
